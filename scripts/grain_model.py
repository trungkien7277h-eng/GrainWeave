"""Exact PyTorch port of the existing 39-channel grain-state model."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GrainStateModel(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.names = tuple(sorted(weights))
        self.weights = nn.ParameterDict(
            {
                name.replace(".", "__"): nn.Parameter(torch.from_numpy(weights[name].copy()))
                for name in self.names
            }
        )
        self.register_buffer(
            "loss_weights",
            torch.tensor([5.0] + [1.5] * 8 + [1.0] * 9 + [0.6] * 21, dtype=torch.float32),
        )

    def p(self, name):
        return self.weights[name.replace(".", "__")]

    def named_flat(self):
        return {name: self.p(name) for name in self.names}

    def linear(self, x, name):
        return F.linear(x, self.p(name + ".w").T, self.p(name + ".b"))

    def forward(self, features, batch):
        load = batch["load"][:, None, :].expand(-1, features.shape[1], -1)
        h = F.gelu(self.linear(torch.cat((features, load), -1), "embed"), approximate="tanh")
        for i in (1, 2):
            h = h + F.gelu(
                self.linear(h, f"self{i}") + self.linear(torch.bmm(batch["adj"], h), f"msg{i}"),
                approximate="tanh",
            )
        pooled = (h * batch["volume"][..., None]).sum(1)
        macro = self.linear(
            F.gelu(
                self.linear(torch.cat((pooled, batch["load"]), -1), "macro0"), approximate="tanh"
            ),
            "macro_out",
        )
        raw = self.linear(F.gelu(self.linear(h, "grain0"), approximate="tanh"), "grain_out")
        centered = raw - (raw * batch["volume"][..., None]).sum(1, keepdim=True)
        return macro[:, None, :] + centered

    def objective(self, features, batch, target):
        pred = self(features, batch)
        volume = batch["volume"][..., None]
        true_macro = (target * volume).sum(1)
        pred_macro = (pred * volume).sum(1)
        macro = (((true_macro - pred_macro) ** 2) * self.loss_weights).mean()
        relative = (
            (((target - true_macro[:, None, :]) - (pred - pred_macro[:, None, :])) ** 2)
            * self.loss_weights
        ).mean()
        return macro + 1.5 * relative
