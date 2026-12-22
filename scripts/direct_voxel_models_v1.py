"""Pure, label-free direct voxel networks for periodic input grids.

No data loading, normalization fitting, device selection, or training occurs here.
All network tensors use channels-first [B, C, D, H, W].  The caller controls
dtype/device and supplies normalized initial channels in this exact order:
static12, rotated stiffness21, broadcast grain base46, then u/u**2/u**3.

Usage::

    model = build_model("periodic_cnn_matched").to(device=device, dtype=dtype)
    # initial: [B, 79, 12, 12, 12]; u: scalar, [B], or [B, 1].
    encoded = anchored_prediction(model, initial, u, residual_scale)

``model(x82)`` is the unanchored raw network. ``anchored_prediction`` executes
two raw forwards, without caching or detaching the zero-load branch, and returns
18 encoded channels P9/1e8 Pa and 100*(F-I)9. It adds no grain mean or projection.
Convert encoded P to MPa by multiplying by 100; convert encoded F by dividing
by 100 and adding the identity matrix after reshaping its nine components.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


INITIAL_CHANNELS = 79
INPUT_CHANNELS = 82
OUTPUT_CHANNELS = 18
EXPECTED_PARAMETERS = {
    "periodic_cnn_matched": 47351,
    "periodic_unet_matched": 45703,
}


def periodic_pad3d(x: Tensor, radius: int) -> Tensor:
    """Wrap all three spatial axes with basic slices/cat, including corners.

    A radius no larger than any spatial axis is sufficient for all convolutions
    here (radius 1 or 2). No host reads or device-specific padding op is used.
    """
    if x.ndim != 5:
        raise ValueError("Expected [B,C,D,H,W].")
    if radius < 0 or any(radius > size for size in x.shape[-3:]):
        raise ValueError("Padding radius must lie between 0 and each axis size.")
    if radius == 0:
        return x
    x = torch.cat((x[..., -radius:], x, x[..., :radius]), dim=4)
    x = torch.cat((x[:, :, :, -radius:, :], x, x[:, :, :, :radius, :]), dim=3)
    return torch.cat((x[:, :, -radius:, :, :], x, x[:, :, :radius, :, :]), dim=2)


class PeriodicConv3d(nn.Module):
    """Biased 3x3x3 convolution with explicit periodic padding."""

    def __init__(self, in_channels: int, out_channels: int, dilation: int = 1):
        super().__init__()
        self.dilation = int(dilation)
        if self.dilation < 1:
            raise ValueError("Dilation must be positive.")
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=0,
            dilation=self.dilation,
            bias=True,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(periodic_pad3d(x, self.dilation))


def _check_raw_input(x: Tensor) -> None:
    if x.ndim != 5 or x.shape[1] != INPUT_CHANNELS:
        raise ValueError("Raw input must be [B,82,D,H,W].")


class PeriodicCNN(nn.Module):
    """82->13 stem, four residual width-13 layers, then 13->18 linear head.

    Dilation sequence is (1,1,2,2,1). The four residual blocks compute
    h <- h + GELU(conv(h)), with tanh GELU. There is no post-add activation,
    normalization layer, projection shortcut, dropout, or learned scale.
    """

    architecture_name = "periodic_cnn_matched"

    def __init__(self):
        super().__init__()
        self.stem = PeriodicConv3d(INPUT_CHANNELS, 13, dilation=1)
        self.hidden = nn.ModuleList([PeriodicConv3d(13, 13, dilation=d) for d in (1, 2, 2, 1)])
        self.activation = nn.GELU(approximate="tanh")
        self.head = nn.Conv3d(13, OUTPUT_CHANNELS, kernel_size=1, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        _check_raw_input(x)
        h = self.activation(self.stem(x))
        for layer in self.hidden:
            h = h + self.activation(layer(h))
        return self.head(h)


class _DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.first = PeriodicConv3d(in_channels, out_channels)
        self.second = PeriodicConv3d(out_channels, out_channels)
        self.activation = nn.GELU(approximate="tanh")

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.second(self.activation(self.first(x))))


class PeriodicUNet(nn.Module):
    """Periodic U-Net with widths (5,10,20), average pool and nearest upsample.

    The intended grid is 12->6->3. Fixed stride-2 pooling introduces phase
    dependence: periodic padding does not guarantee one-voxel shift equivariance.
    Both fine-resolution skip connections are retained. No normalization layers
    or additional projection convolutions are present.
    """

    architecture_name = "periodic_unet_matched"

    def __init__(self):
        super().__init__()
        self.encoder12 = _DoubleConv(INPUT_CHANNELS, 5)
        self.encoder6 = _DoubleConv(5, 10)
        self.bottleneck3 = _DoubleConv(10, 20)
        self.pool = nn.AvgPool3d(kernel_size=2, stride=2, padding=0)
        self.decoder6 = _DoubleConv(30, 10)
        self.decoder12 = _DoubleConv(15, 5)
        self.head = nn.Conv3d(5, OUTPUT_CHANNELS, kernel_size=1, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        _check_raw_input(x)
        if any(size < 4 or size % 4 != 0 for size in x.shape[-3:]):
            raise ValueError("U-Net spatial axes must be positive multiples of 4.")
        skip12 = self.encoder12(x)
        skip6 = self.encoder6(self.pool(skip12))
        h = self.bottleneck3(self.pool(skip6))
        h = F.interpolate(h, size=skip6.shape[-3:], mode="nearest")
        h = self.decoder6(torch.cat((h, skip6), dim=1))
        h = F.interpolate(h, size=skip12.shape[-3:], mode="nearest")
        h = self.decoder12(torch.cat((h, skip12), dim=1))
        return self.head(h)


def parameter_count(model: nn.Module) -> int:
    """Count all deployed parameters, including convolution biases."""
    return sum(parameter.numel() for parameter in model.parameters())


def build_model(name: str) -> nn.Module:
    """Instantiate exactly one draft architecture and verify its real count."""
    constructors = {
        "periodic_cnn_matched": PeriodicCNN,
        "periodic_unet_matched": PeriodicUNet,
    }
    if name not in constructors:
        raise ValueError(f"Unknown architecture {name!r}; use {tuple(constructors)}.")
    model = constructors[name]()
    actual = parameter_count(model)
    if actual != EXPECTED_PARAMETERS[name]:
        raise RuntimeError(f"Parameter mismatch for {name}: {actual}.")
    return model


def assemble_input(initial: Tensor, u: Tensor) -> Tensor:
    """Append broadcast [u,u^2,u^3] to 79 normalized initial channels.

    ``u`` is a tensor scalar, [B], or [B,1], already on the same device and
    dtype as ``initial``. A scalar is broadcast over the batch. No implicit
    conversion, data loading, or statistics fitting occurs.
    """
    if initial.ndim != 5 or initial.shape[1] != INITIAL_CHANNELS:
        raise ValueError("Initial input must be [B,79,D,H,W].")
    if u.device != initial.device or u.dtype != initial.dtype:
        raise ValueError("u and initial must have identical device and dtype.")
    batch = initial.shape[0]
    if u.ndim == 0:
        u = u.reshape(1).expand(batch)
    elif u.shape == (batch, 1):
        u = u[:, 0]
    elif u.shape != (batch,):
        raise ValueError("u must be scalar, [B], or [B,1].")
    load = torch.stack((u, u * u, u * u * u), dim=1)
    load = load.reshape(batch, 3, 1, 1, 1).expand(batch, 3, *initial.shape[-3:])
    return torch.cat((initial, load), dim=1)


def anchored_prediction(
    model: nn.Module,
    initial: Tensor,
    u: Tensor,
    residual_scale: Tensor,
) -> Tensor:
    """Return full encoded P/F field using the uncached two-forward anchor.

    ``residual_scale`` has shape [18] and the caller's dtype/device. It is a
    fixed training-derived output scale, not a predicted or reference grain
    state. Gradients flow through both raw forwards. At exactly u=0 the two
    deterministic inputs coincide and the encoded output is zero (P=0,F=I).
    """
    if residual_scale.shape != (OUTPUT_CHANNELS,):
        raise ValueError("residual_scale must be [18].")
    if residual_scale.device != initial.device or residual_scale.dtype != initial.dtype:
        raise ValueError("residual_scale and initial must match device and dtype.")
    loaded = assemble_input(initial, u)
    zero_load = torch.zeros_like(loaded[:, INITIAL_CHANNELS:])
    unloaded = torch.cat((initial, zero_load), dim=1)
    difference = model(loaded) - model(unloaded)
    return difference * residual_scale.reshape(1, OUTPUT_CHANNELS, 1, 1, 1)
