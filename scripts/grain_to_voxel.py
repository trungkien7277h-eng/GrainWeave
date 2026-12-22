"""Network definitions and losses for the mixed-grid comparison.

The archive-specific loader, weights inventory and launch code have been
omitted. The module accepts prepared banks. See METHODS.md for the schema.
"""
from __future__ import annotations
import itertools
import numpy as np
import torch
from torch import nn
from direct_voxel_models_v1 import anchored_prediction, build_model
from grain_spatial_model_v1 import SpatialGrainModel
from grain_initialisation import objective as grain_objective
from voxel_model_v1 import VoxelDecoder


INDEX = np.r_[np.arange(0, 129, 4), np.arange(144, 641, 16)].astype(np.int64)
LOAD = (INDEX.astype(np.float64) / 128.0 * 0.2).astype(np.float32)


def tensor(value, device, dtype=torch.float32):
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    array = np.asarray(value)
    if not array.flags.writeable:
        array = np.array(array, copy=True)
    return torch.as_tensor(array, device=device, dtype=dtype)


def load_factors(frames, device):
    return tensor(LOAD[np.asarray(frames, dtype=np.int64)], device)


def periodic_lookup(n, device):
    grid = np.arange(n**3).reshape(n, n, n)
    index = np.empty((n**3, 128), dtype=np.int64)
    for channels, offset in zip(
        np.array_split(np.arange(128), 27), itertools.product((-1, 0, 1), repeat=3)
    ):
        index[:, channels] = np.roll(grid, offset, (0, 1, 2)).reshape(-1, 1)
    return tensor(index, device, torch.long)


class Bucket:
    """Precompute geometry-dependent constants once on the model device."""

    def __init__(self, bank, norm, device, kind):
        self.bank = bank
        grain = np.asarray(bank["grain"])
        count, *grid = grain.shape
        self.grid = tuple(grid)
        self.g = bank["volume"].shape[1]
        if len(set(grid)) != 1 or (self.g, grid[0]) not in ((10, 12), (20, 16), (30, 18)):
            raise ValueError(f"Unexpected grain/grid bucket: {self.g}, {grid}")
        if (
            bank["base"].shape != (count, self.g, 46)
            or bank["stiffness21"].shape != (count, self.g, 21)
            or bank["static"].shape != (count, *grid, 12)
        ):
            raise ValueError("Initial feature bank has unexpected dimensions")
        voxel_ids = grain.reshape(count, -1).astype(np.int64)
        self.ids = tensor(voxel_ids, device, torch.long)
        nvox = voxel_ids.shape[1]
        if kind in ("grain", "H"):
            onehot = np.eye(self.g, dtype=np.float32)[voxel_ids]
            self.counts = tensor(onehot.sum(axis=1), device)
            self.onehot = tensor(onehot, device)
        if kind == "grain":
            base = np.concatenate((bank["base"], bank["stiffness21"]), axis=-1)
            self.base = tensor(base, device)
            self.volume = tensor(bank["volume"], device)
            self.eye = torch.eye(self.g, device=device)
            self.lookup = periodic_lookup(grid[0], device)

        # Normalize on host with the exact original casting order. Small chunks
        # avoid materializing a full float64 bank or multiple NPU copies.
        nfeatures = 79 if kind == "CNN" else 33
        features = np.empty((count, nvox, nfeatures), dtype=np.float32)
        for start in range(0, count, 16):
            stop = min(start + 16, count)
            sl = slice(start, stop)
            ids = voxel_ids[sl]
            row = np.arange(stop - start)[:, None]
            static = bank["static"][sl].reshape(stop - start, nvox, 12)
            c21 = bank["stiffness21"][sl].astype(np.float64)
            if kind == "grain":
                static = static.astype(np.float64)
                c21 = (c21 - norm["c21_mean"]) / norm["c21_std"]
            else:
                c21 = (c21 - norm["extra_mean"]) / norm["extra_std"]
            features[sl, :, :12] = (static - norm["static_mean"]) / norm["static_std"]
            features[sl, :, 12:33] = c21[row, ids]
            if kind == "CNN":
                features[sl, :, 33:] = bank["base"][sl][row, ids]
        if kind == "CNN":
            data = features.reshape(count, *grid, 79).transpose(0, 4, 1, 2, 3)
            self.initial = tensor(np.ascontiguousarray(data), device)
        else:
            self.initial = tensor(features, device)


class Core(nn.Module):
    def __init__(self, norm, device, kind):
        super().__init__()
        self.norm = norm
        self.device = device
        self.kind = kind
        self.buckets = {}

    def bucket(self, bank):
        key = id(bank)
        if key not in self.buckets:
            self.buckets[key] = Bucket(bank, self.norm, self.device, self.kind)
        return self.buckets[key]

    def load_checkpoint(self, path):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        # The lookup is a derived buffer. Stored checkpoints use the 12^3
        # canonical one; each subsequent forward selects the right grid.
        if self.kind == "grain":
            self.network.encoder.lookup = periodic_lookup(12, self.device)
        self.network.load_state_dict(payload["model"], strict=True)

    def export_state(self):
        result = {k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()}
        if self.kind == "grain":
            result["encoder.lookup"] = periodic_lookup(12, "cpu")
        return result


class GrainCore(Core):
    def __init__(self, norm, device, seed=20261):
        super().__init__(norm, device, "grain")
        torch.manual_seed(seed)
        self.network = SpatialGrainModel("shift", seed).to(device)
        self.scale = tensor(norm["scale"], device)
        if self.scale.shape != (39,) or not bool((self.scale > 0).all()):
            raise ValueError("Expected 39 positive grain scales")
        if sum(p.numel() for p in self.network.parameters()) != 67550:
            raise ValueError("Unexpected grain network parameter count")

    def normalized(self, bank, slots, frames):
        b = self.bucket(bank)
        slots = np.asarray(slots, dtype=np.int64)
        unique, inverse = np.unique(slots, return_inverse=True)
        unique_rows = tensor(unique, self.device, torch.long)
        rows = tensor(slots, self.device, torch.long)
        self.network.encoder.lookup = b.lookup
        latent = self.network.encode(
            b.initial.index_select(0, unique_rows), b.onehot.index_select(0, unique_rows)
        )
        load = load_factors(frames, self.device)
        volume = b.volume.index_select(0, rows)
        batch = dict(
            x=b.base.index_select(0, rows),
            volume=volume,
            load=torch.stack((load, load * load, load * load * load), dim=-1),
            adj=b.eye.unsqueeze(0).expand(len(slots), -1, -1).contiguous(),
        )
        pred = self.network(batch, latent.index_select(0, tensor(inverse, self.device, torch.long)))
        return pred, volume

    def predict(self, bank, slots, frames):
        normalized, _ = self.normalized(bank, slots, frames)
        return normalized * self.scale

    def loss(self, bank, slots, frames, means39):
        pred, volume = self.normalized(bank, slots, frames)
        target = tensor(means39, self.device) / self.scale
        if target.shape != pred.shape:
            raise ValueError("Wrong grain39 target shape")
        return grain_objective(pred, target, volume, self.network.loss_weights)


def broadcast_grain(values, ids, grid):
    nc = values.shape[-1]
    return torch.gather(values, 1, ids[..., None].expand(-1, -1, nc)).reshape(len(ids), *grid, nc)


class FieldCore(Core):
    def __init__(self, kind, norm, device, seed=20261):
        if kind not in ("H", "CNN"):
            raise ValueError("Expected H or CNN")
        super().__init__(norm, device, kind)
        torch.manual_seed(seed + 90000)
        self.network = (
            VoxelDecoder(51, seed + 90000, dilations=(1, 2, 3))
            if kind == "H"
            else build_model("periodic_cnn_matched")
        ).to(device)
        self.scale = tensor(norm["residual_scale"], device)
        if self.scale.shape != (18,) or not bool((self.scale > 0).all()):
            raise ValueError("Expected 18 positive field scales")
        if kind == "H":
            self.mean = tensor(norm["grain_mean"], device)
            self.std = tensor(norm["grain_std"], device)
        if sum(p.numel() for p in self.network.parameters()) != {"H": 5514, "CNN": 47351}[kind]:
            raise ValueError("Unexpected field network parameter count")

    def field(self, bank, slots, frames, condition18):
        b = self.bucket(bank)
        rows = tensor(slots, self.device, torch.long)
        initial = b.initial.index_select(0, rows)
        if self.kind == "CNN":
            if condition18 is not None:
                raise ValueError("Direct CNN inputs exclude teacher predictions")
            full = anchored_prediction(
                self.network, initial, load_factors(frames, self.device), self.scale
            ).permute(0, 2, 3, 4, 1)
            return full, None, None, None
        if condition18 is None:
            raise ValueError("Decoder requires the frozen grain PF18 predictions")
        condition = tensor(condition18, self.device).detach()
        if condition.shape != (len(slots), b.g, 18):
            raise ValueError("Incorrect grain condition dimensions")
        ids = b.ids.index_select(0, rows)
        onehot, counts = b.onehot.index_select(0, rows), b.counts.index_select(0, rows)
        coarse = broadcast_grain(condition, ids, b.grid)
        static = initial.reshape(len(slots), *b.grid, 33)
        x = torch.cat(((coarse - self.mean) / self.std, static), dim=-1)
        x0 = torch.cat(((-self.mean / self.std).expand_as(coarse), static), dim=-1)
        z = self.network(x, x0, onehot, ids, counts)
        return coarse + z * self.scale, coarse, z, (b, ids, onehot, counts)

    def predict(self, bank, slots, frames, condition18=None):
        full, coarse, z, _ = self.field(bank, slots, frames, condition18)
        return full, coarse, None if z is None else z * self.scale

    def loss(self, bank, slots, frames, target18, condition18=None, true_means=None):
        full, _, z, groups = self.field(bank, slots, frames, condition18)
        truth = tensor(target18, self.device)
        if truth.shape != full.shape:
            raise ValueError("Wrong field target dimensions")
        if self.kind == "CNN":
            return VoxelDecoder.objective(full / self.scale, truth / self.scale)
        b, ids, onehot, counts = groups
        if true_means is None:
            flat = truth.reshape(len(slots), -1, 18)
            gm = torch.bmm(onehot.transpose(1, 2), flat) / counts[..., None]
        else:
            gm = tensor(true_means, self.device)[..., :18]
        if gm.shape != (len(slots), b.g, 18):
            raise ValueError("Wrong true grain mean dimensions")
        target = (truth - broadcast_grain(gm, ids, b.grid)) / self.scale
        return VoxelDecoder.objective(z, target)


def cell_condition(module, args):
    x, x0, onehot, ids, counts = args
    z = x[..., :18]
    # Equal-volume voxels. Averaging after the fixed affine scaling is equivalent
    # to averaging the 18 physical components first. Centre before summing for
    # exact preservation of a constant input, including the unloaded state.
    anchor = z[:, :1, :1, :1, :]
    mean = anchor + (z - anchor).mean((1, 2, 3), keepdim=True)
    xbar = torch.cat((mean.expand_as(z), x[..., 18:]), dim=-1)
    return xbar, x0, onehot, ids, counts


def condition_control(core):
    """Register at initialisation, before optimisation. Retain through evaluation."""
    if core.kind != "H":
        raise ValueError("A G–V decoder is required")
    if getattr(core, "_uses_cell_state", False):
        raise ValueError("Uniform input is already enabled")
    core._uses_cell_state = True
    return core.network.register_forward_pre_hook(cell_condition)
