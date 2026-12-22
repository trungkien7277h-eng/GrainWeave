"""Model adapters for the direct baselines and uniform-input control."""
import torch
from grain_to_voxel import Core, FieldCore, condition_control, load_factors, tensor
from cnn_grain39_aux import CNNGrain39Aux, combine_loss
from voxel_model_v1 import VoxelDecoder
from direct_voxel_models_v1 import build_model
from fno3d import FNO3d
from unet_model import PeriodicUNet

HIERARCHICAL = ("H", "uniform")
DIRECT = ("CNN", "FNO", "UNet", "CNN39")


class DirectCore(FieldCore):
    """Shared 79+3 input, anchor and objective. Only CNN39 has an extra training head."""

    def __init__(self, kind, norm, device, seed=20261, scale39=None):
        Core.__init__(self, norm, device, "CNN")
        torch.manual_seed(seed + 90000)
        if kind == "FNO":
            network = FNO3d()
        elif kind == "UNet":
            network = PeriodicUNet()
        elif kind == "CNN39":
            network = CNNGrain39Aux(
                build_model("periodic_cnn_matched"), auxiliary_seed=seed + 139000
            )
            self.scale39 = tensor(scale39, device) if scale39 is not None else None
        else:
            raise ValueError("Unknown direct model")
        self.network = network.to(device)
        self.scale = tensor(norm["residual_scale"], device)
        if self.scale.shape != (18,) or not bool((self.scale > 0).all()):
            raise ValueError("Expected 18 positive field scales")
        self.baseline = kind

    def loss(self, bank, slots, frames, target18, condition18=None, true_means=None):
        if self.baseline != "CNN39":
            return super().loss(bank, slots, frames, target18, condition18, true_means)
        if self.scale39 is None or true_means is None or condition18 is not None:
            raise ValueError("CNN39 requires training scales and grain targets only")
        b = self.bucket(bank)
        rows = tensor(slots, self.device, torch.long)
        ids = b.ids.index_select(0, rows)
        onehot = torch.nn.functional.one_hot(ids, num_classes=b.g).to(self.scale.dtype)
        counts = onehot.sum(1)
        p = self.network.predict(
            b.initial.index_select(0, rows),
            load_factors(frames, self.device),
            self.scale,
            onehot,
            counts,
            self.scale39,
            auxiliary_enabled=True,
        )
        main = VoxelDecoder.objective(
            p.field / self.scale, tensor(target18, self.device) / self.scale
        )
        loss, _ = combine_loss(
            main,
            p.grain39,
            tensor(true_means, self.device),
            self.scale39,
            auxiliary_weight=1.0,
            volume=counts / counts.sum(1, keepdim=True),
        )
        return loss


def field_model(kind, norm, device, seed=20261, scale39=None):
    if kind in HIERARCHICAL:
        core = FieldCore("H", norm, device, seed)
        if kind == "uniform":
            condition_control(core)
        return core
    if kind == "CNN":
        return FieldCore(kind, norm, device, seed)
    return DirectCore(kind, norm, device, seed, scale39)
