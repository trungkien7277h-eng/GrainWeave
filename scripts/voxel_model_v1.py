"""Periodic 18-channel residual decoder with exact grain-mean projection."""
import zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class VoxelDecoder(nn.Module):
    def __init__(self, features, seed, width=24, dilations=(1, 1, 1)):
        super().__init__()
        self.width = width
        self.dilations = tuple(dilations)
        self.params = nn.ParameterDict()
        shapes = {"stem": (features, width), "out": (width, 18)}
        for i in range(3):
            shapes["mix" + str(i)] = (width, width)
        for name, (ni, no) in shapes.items():
            rng = np.random.default_rng(seed + zlib.crc32(name.encode()))
            w = (rng.normal(size=(ni, no)) / np.sqrt(ni)).astype(np.float32)
            if name == "out":
                w *= 0
            self.params[name + "_w"] = nn.Parameter(torch.from_numpy(w))
            self.params[name + "_b"] = nn.Parameter(torch.zeros(no))
        for i in range(3):
            rng = np.random.default_rng(seed + zlib.crc32(("depth" + str(i)).encode()))
            self.params["depth" + str(i)] = nn.Parameter(
                torch.from_numpy((rng.normal(size=(27, width)) / np.sqrt(27)).astype(np.float32))
            )
            self.params["db" + str(i)] = nn.Parameter(torch.zeros(width))

    def point(self, x, name):
        return F.linear(x, self.params[name + "_w"].T, self.params[name + "_b"])

    def raw(self, x):
        h = F.gelu(self.point(x, "stem"), approximate="tanh")
        for block, dilation in enumerate(self.dilations):
            offsets = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
            shifted = torch.stack(
                [
                    torch.roll(h, shifts=tuple(dilation * v for v in off), dims=(1, 2, 3))
                    for off in offsets
                ],
                dim=-2,
            )
            z = (shifted * self.params["depth" + str(block)]).sum(-2) + self.params[
                "db" + str(block)
            ]
            h = h + F.gelu(
                self.point(F.gelu(z, approximate="tanh"), "mix" + str(block)), approximate="tanh"
            )
        return self.point(h, "out")

    def forward(self, x, xzero, onehot, ids, counts):
        raw = self.raw(x) - self.raw(xzero)
        flat = raw.reshape(len(raw), -1, 18)
        means = torch.bmm(onehot.transpose(1, 2), flat) / counts[..., None]
        broad = torch.gather(means, 1, ids[..., None].expand(-1, -1, 18))
        return (flat - broad).reshape(raw.shape)

    @staticmethod
    def objective(pred, target):
        point = ((pred - target) ** 2).mean()
        gradient = (
            sum(
                ((torch.roll(pred, -1, a) - pred - torch.roll(target, -1, a) + target) ** 2).mean()
                for a in (1, 2, 3)
            )
            / 3
        )
        return point + 0.15 * gradient
