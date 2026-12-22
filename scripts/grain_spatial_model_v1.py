"""Initial spatial encoding to grain states; no label or load access in encoder."""
import itertools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import grain_C21_adapter_v1 as base


def shift_index():
    grid = np.arange(1728).reshape(12, 12, 12)
    offsets = list(itertools.product((-1, 0, 1), repeat=3))
    groups = np.array_split(np.arange(128), 27)
    idx = np.empty((1728, 128), np.int64)
    for channels, off in zip(groups, offsets):
        idx[:, channels] = np.roll(grid, off, (0, 1, 2)).reshape(-1, 1)
    return idx


class StaticEncoder(nn.Module):
    def __init__(self, spatial):
        super().__init__()
        self.spatial = spatial
        self.l1 = nn.Linear(33, 128)
        self.l2 = nn.Linear(128, 128)
        self.l3 = nn.Linear(128, 16)
        self.register_buffer("lookup", torch.from_numpy(shift_index()))

    def shift(self, x):
        return torch.gather(x, 1, self.lookup[None].expand(x.shape[0], -1, -1))

    def forward(self, x):
        h = F.gelu(self.l1(x), approximate="tanh")
        if self.spatial:
            h = self.shift(h)
        h = F.gelu(self.l2(h), approximate="tanh")
        if self.spatial:
            h = self.shift(h)
        return self.l3(h)


def wide_weights(seed, width=106):
    rng = np.random.default_rng(seed)
    out = {}
    shapes = {
        "embed": (49, width),
        "macro0": (width + 3, 48),
        "macro_out": (48, 39),
        "grain0": (width, 48),
        "grain_out": (48, 39),
    }
    for i in [1, 2]:
        shapes.update({f"self{i}": (width, width), f"msg{i}": (width, width)})
    for name, (ni, no) in shapes.items():
        out[name + ".w"] = (rng.normal(size=(ni, no)) / np.sqrt(ni)).astype(np.float32)
        if name.endswith("_out"):
            out[name + ".w"] *= 0
        out[name + ".b"] = np.zeros(no, np.float32)
    w = out["embed.w"]
    out["embed.w"] = np.concatenate([w[:46], np.zeros((21, width), np.float32), w[46:]], 0)
    return out


class SpatialGrainModel(nn.Module):
    def __init__(self, arm, seed):
        super().__init__()
        assert arm in ["summary106", "point", "shift"]
        self.arm = arm
        if arm == "summary106":
            weights = wide_weights(seed)
            self.encoder = None
        else:
            weights = base.weights(seed)
            w = weights["embed.w"]
            weights["embed.w"] = np.concatenate([w[:67], np.zeros((16, 80), np.float32), w[67:]], 0)
            torch.manual_seed(seed + 60000)
            self.encoder = StaticEncoder(arm == "shift")
        self.head = base.GrainStateModel(weights)

    @property
    def loss_weights(self):
        return self.head.loss_weights

    def encode(self, x, onehot):
        if self.encoder is None:
            return None
        h = self.encoder(x)
        return torch.bmm(onehot.transpose(1, 2), h) / onehot.sum(1)[..., None]

    def forward(self, b, latent=None):
        x = b["x"] if latent is None else torch.cat([b["x"], latent], -1)
        q = self.head(x, b)
        z = dict(b, load=torch.zeros_like(b["load"]))
        return q - self.head(x, z)
