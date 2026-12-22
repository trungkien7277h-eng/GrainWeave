"""Extend the initial 46 grain descriptors with the 21 elastic coefficients."""
import numpy as np
from grain_model import GrainStateModel
import grain_initialisation as _original


def expand_weights(old):
    result = {k: v.copy() for k, v in old.items()}
    w = old["embed.w"]
    assert w.shape == (49, 80)
    result["embed.w"] = np.concatenate((w[:46], np.zeros((21, 80), np.float32), w[46:]), axis=0)
    return result


def weights(seed):
    return expand_weights(_original.weights(seed))
