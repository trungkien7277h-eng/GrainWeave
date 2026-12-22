"""CNN39 auxiliary-supervision module; no data access or training runner.

The existing CNN field forward remains unchanged. The first 18 auxiliary
predictions are the actual field's volume means within each grain; a small
training-only head predicts the other 21 state increments from pooled shared
hidden features. This avoids a second, inconsistent grain-P/F prediction.

Encoded target order, verified against the extraction convention:
  0:9   first Piola-Kirchhoff P (row-major) / 1e8 Pa;
  9:18  (F - I) (row-major) * 100;
 18:27  (Fp - Fp_at_zero_load) (row-major) * 100;
 27:39  (xi_sl - xi_sl_at_zero_load), original 12-slip-system order / 1e6 Pa.

The caller supplies the frozen H fold6 deployment target scale: fitted at
indices 128/256/384/512/640, standard deviation over case/time/grain, floor .02,
float32, no mean subtraction. The auxiliary objective reproduces the H teacher's
39-channel loss and weights. The complete CNN and H supervision/training remain
different: the unchanged CNN main objective is a full-field objective.
This module never fits normalization, loads labels or selects checkpoints.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn

from direct_voxel_models_v1 import (
    INITIAL_CHANNELS,
    PeriodicCNN,
    anchored_prediction,
    assemble_input,
    parameter_count,
)

BASE_PARAMETERS = 47351
AUX_PARAMETERS = 13 * 21
TEACHER_LOSS_WEIGHTS = (5.0,) + (1.5,) * 8 + (1.0,) * 9 + (0.6,) * 21


@dataclass
class Prediction:
    field: Tensor  # [B,D,H,W,18], original encoded CNN output
    grain39: Tensor | None  # [B,G,39]; None when auxiliary is disabled


def _scale(scale: Tensor, length: int, reference: Tensor) -> None:
    if (
        scale.shape != (length,)
        or scale.dtype != reference.dtype
        or scale.device != reference.device
    ):
        raise ValueError(f"Scale must be [{length}] with the prediction dtype/device.")
    if scale.requires_grad or not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
        raise ValueError(
            "Scale must be frozen, finite and strictly positive; no automatic epsilon floor."
        )


def validate_groups(onehot: Tensor, counts: Tensor, field: Tensor) -> None:
    """Check real voxel membership; counts define a mean *within* each grain."""
    batch, voxels = field.shape[0], math.prod(field.shape[1:4])
    if onehot.ndim != 3 or onehot.shape[:2] != (batch, voxels):
        raise ValueError("Membership must be [B, D*H*W, G].")
    if counts.shape != (batch, onehot.shape[2]):
        raise ValueError("Counts must be [B,G].")
    if any(x.dtype != field.dtype or x.device != field.device for x in (onehot, counts)):
        raise ValueError("Membership, counts and field must share dtype/device.")
    if onehot.requires_grad or counts.requires_grad:
        raise ValueError("Grain membership and counts must be frozen.")
    if not bool(((onehot == 0) | (onehot == 1)).all()) or not bool((onehot.sum(2) == 1).all()):
        raise ValueError("Each voxel must belong to exactly one grain.")
    if not bool((counts > 0).all()) or not torch.equal(onehot.sum(1), counts):
        raise ValueError("Positive counts must equal actual voxel membership counts.")


def grain_mean(channel_last: Tensor, onehot: Tensor, counts: Tensor) -> Tensor:
    """The caller validates membership once; gradients propagate to voxels."""
    flat = channel_last.reshape(len(channel_last), -1, channel_last.shape[-1])
    return torch.bmm(onehot.transpose(1, 2), flat) / counts[..., None]


class CNNGrain39Aux(nn.Module):
    """Original PeriodicCNN plus a bias-free 13->21 pooled auxiliary head.

    Pass an already initialized backbone. Auxiliary initialization uses a CPU
    forked RNG, never reseeds an accelerator, and restores the caller's CPU RNG.
    All field deployment can keep using forward/anchored_prediction unchanged.
    """

    def __init__(self, backbone: PeriodicCNN, auxiliary_seed: int):
        super().__init__()
        if not isinstance(backbone, PeriodicCNN) or parameter_count(backbone) != BASE_PARAMETERS:
            raise ValueError("Expected the frozen 47,351-parameter PeriodicCNN.")
        self.backbone = backbone
        reference = next(backbone.parameters())
        with torch.random.fork_rng(devices=[]):
            # Unlike torch.manual_seed, this changes only the CPU generator.
            torch.random.default_generator.manual_seed(int(auxiliary_seed))
            head = nn.Linear(13, 21, bias=False, device="cpu", dtype=reference.dtype)
        self.auxiliary_head = head.to(device=reference.device, dtype=reference.dtype)
        assert parameter_count(self.auxiliary_head) == AUX_PARAMETERS
        assert parameter_count(self) == BASE_PARAMETERS + AUX_PARAMETERS

    def forward(self, raw_input: Tensor) -> Tensor:
        """Exactly the original raw field forward; the auxiliary head is unused."""
        return self.backbone(raw_input)

    def _raw_and_hidden(self, raw_input: Tensor) -> tuple[Tensor, Tensor]:
        # Same order and operations as PeriodicCNN.forward, with h retained.
        model = self.backbone
        h = model.activation(model.stem(raw_input))
        for layer in model.hidden:
            h = h + model.activation(layer(h))
        return model.head(h), h

    def predict(
        self,
        initial: Tensor,
        load: Tensor,
        residual_scale: Tensor,
        onehot: Tensor | None = None,
        counts: Tensor | None = None,
        scale39: Tensor | None = None,
        *,
        auxiliary_enabled: bool,
    ) -> Prediction:
        if not auxiliary_enabled:
            field = anchored_prediction(self.backbone, initial, load, residual_scale)
            # Match direct_voxel_data_v1.predict, including its noncontiguous
            # view: changing strides can change floating-point loss reduction.
            return Prediction(field.permute(0, 2, 3, 4, 1), None)
        _scale(residual_scale, 18, initial)
        if scale39 is None or onehot is None or counts is None:
            raise ValueError("Enabled auxiliary prediction requires scale39 and grain membership.")
        _scale(scale39, 39, initial)
        loaded = assemble_input(initial, load)
        unloaded = torch.cat((initial, torch.zeros_like(loaded[:, INITIAL_CHANNELS:])), dim=1)
        raw, h = self._raw_and_hidden(loaded)
        raw0, h0 = self._raw_and_hidden(unloaded)
        field = (raw - raw0) * residual_scale.reshape(1, 18, 1, 1, 1)
        field = field.permute(0, 2, 3, 4, 1)
        validate_groups(onehot, counts, field)
        pf18 = grain_mean(field, onehot, counts)
        hp = grain_mean(h.permute(0, 2, 3, 4, 1), onehot, counts)
        hp0 = grain_mean(h0.permute(0, 2, 3, 4, 1), onehot, counts)
        # No detach or cached zero branch: gradients flow through both loads.
        other21 = (self.auxiliary_head(hp) - self.auxiliary_head(hp0)) * scale39[18:]
        return Prediction(field, torch.cat((pf18, other21), dim=-1))


def auxiliary_loss(
    prediction39: Tensor,
    target39: Tensor,
    scale39: Tensor,
    volume: Tensor,
    *,
    loss_weights: Tensor | None = None,
) -> dict[str, Tensor]:
    """Exact H39 objective on normalized predictions, plus component diagnostics.

    Macro means use actual grain-volume fractions. Deviations from these means
    are then averaged EQUALLY over grains, as in the original H objective:
      mean(weights * macro_error**2)
        + 1.5 * mean(weights * grain_relative_error**2).
    Channel weights retain their original magnitude, not sum-one normalization.
    """
    if (
        prediction39.ndim != 3
        or prediction39.shape[-1] != 39
        or target39.shape != prediction39.shape
    ):
        raise ValueError("Prediction and target must both be [B,G,39].")
    if (
        target39.device != prediction39.device
        or target39.dtype != prediction39.dtype
        or target39.requires_grad
    ):
        raise ValueError("Targets must be frozen and match prediction dtype/device.")
    if not bool(torch.isfinite(target39).all()) or not bool(torch.isfinite(prediction39).all()):
        raise ValueError("All target and prediction components must be finite.")
    _scale(scale39, 39, prediction39)
    batch, grains, _ = prediction39.shape
    if loss_weights is None:
        loss_weights = prediction39.new_tensor(TEACHER_LOSS_WEIGHTS)
    for weight, shape in ((loss_weights, (39,)), (volume, (batch, grains))):
        if (
            weight.shape != shape
            or weight.device != prediction39.device
            or weight.dtype != prediction39.dtype
        ):
            raise ValueError("Frozen loss weights have incorrect shape/dtype/device.")
        if (
            weight.requires_grad
            or not bool(torch.isfinite(weight).all())
            or not bool((weight >= 0).all())
        ):
            raise ValueError("Loss weights must be frozen, finite and nonnegative.")
    if not torch.equal(loss_weights, prediction39.new_tensor(TEACHER_LOSS_WEIGHTS)):
        raise ValueError(
            "Preserve the verified H39 channel weights exactly; no implicit rescaling."
        )
    if not bool((volume > 0).all()) or not torch.allclose(
        volume.sum(1), prediction39.new_ones(batch), rtol=0, atol=1e-6
    ):
        raise ValueError("Actual positive grain-volume fractions must sum to one in each case.")
    q, y = prediction39 / scale39, target39 / scale39
    qm, ym = (q * volume[..., None]).sum(1), (y * volume[..., None]).sum(1)
    macro_squared = ((qm - ym) ** 2) * loss_weights
    relative_squared = (((q - qm[:, None]) - (y - ym[:, None])) ** 2) * loss_weights
    macro_term, relative_term = macro_squared.mean(), relative_squared.mean()
    per_channel = macro_squared.mean(0) + 1.5 * relative_squared.mean((0, 1))
    return dict(
        total=macro_term + 1.5 * relative_term,
        macro=macro_term,
        grain_relative=relative_term,
        PF18=per_channel[:18].mean(),
        Fp9=per_channel[18:27].mean(),
        slip_resistance12=per_channel[27:].mean(),
    )


def combine_loss(
    main_loss: Tensor,
    prediction39: Tensor | None,
    target39: Tensor | None,
    scale39: Tensor | None,
    *,
    auxiliary_weight: float,
    volume: Tensor | None = None,
    loss_weights: Tensor | None = None,
) -> tuple[Tensor, dict]:
    """Preserve the caller's original CNN objective, then add frozen lambda*L39."""
    if main_loss.ndim != 0 or not math.isfinite(auxiliary_weight) or auxiliary_weight < 0:
        raise ValueError("Expected a scalar main loss and finite nonnegative auxiliary weight.")
    if auxiliary_weight == 0:
        # Exact bypass also leaves all auxiliary-head gradients None.
        return main_loss, dict(enabled=False, auxiliary_weight=0.0)
    if prediction39 is None or target39 is None or scale39 is None or volume is None:
        raise ValueError(
            "Positive auxiliary weight requires prediction, target, frozen scales and volumes."
        )
    aux = auxiliary_loss(prediction39, target39, scale39, volume, loss_weights=loss_weights)
    return main_loss + auxiliary_weight * aux["total"], dict(
        enabled=True, auxiliary_weight=float(auxiliary_weight), **aux
    )
