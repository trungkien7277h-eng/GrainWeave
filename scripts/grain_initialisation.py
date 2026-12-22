"""Initialise the grain head and calculate the scaled grain loss."""
import numpy as np


def weights(seed):
    rng = np.random.default_rng(seed)
    out = {}
    shapes = {
        "embed": (49, 80),
        "macro0": (83, 48),
        "macro_out": (48, 39),
        "grain0": (80, 48),
        "grain_out": (48, 39),
    }
    for i in (1, 2):
        shapes.update({f"self{i}": (80, 80), f"msg{i}": (80, 80)})
    for name, (ni, no) in shapes.items():
        out[name + ".w"] = (rng.normal(size=(ni, no)) / np.sqrt(ni)).astype(np.float32)
        if name.endswith("_out"):
            out[name + ".w"] *= 0
        out[name + ".b"] = np.zeros(no, np.float32)
    return out


def objective(q, y, volume, weight):
    v = volume[..., None]
    qm = (q * v).sum(1)
    ym = (y * v).sum(1)
    return (((qm - ym) ** 2) * weight).mean() + 1.5 * (
        (((q - qm[:, None]) - (y - ym[:, None])) ** 2) * weight
    ).mean()
