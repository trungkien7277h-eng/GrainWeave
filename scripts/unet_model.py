"""Fixed 3D periodic U-Net baseline, reusing the existing CNN/U-Net kernels.

Raw interface: [B,82,D,H,W] -> [B,18,D,H,W]. Widths are (12,24,48),
with two pooling levels, two concatenative skips and nearest upsampling.
Use the existing anchored_prediction adapter for normalization
and the exact zero-load anchor. No response labels, teacher or grain means
enter this network. Pooling gives phase dependence, not one-voxel equivariance.
"""
import torch
from torch import nn
from direct_voxel_models_v1 import PeriodicUNet as _ExistingUNet, _DoubleConv

INPUT_CHANNELS = 82
OUTPUT_CHANNELS = 18
WIDTHS = (12, 24, 48)
EXPECTED_PARAMETERS = 225330


class PeriodicUNet(_ExistingUNet):
    architecture_name = "periodic_unet_12_24_48"

    def __init__(self):
        # Reuse the existing forward verbatim; only the channel widths change.
        nn.Module.__init__(self)
        self.encoder12 = _DoubleConv(INPUT_CHANNELS, 12)
        self.encoder6 = _DoubleConv(12, 24)
        self.bottleneck3 = _DoubleConv(24, 48)
        self.pool = nn.AvgPool3d(kernel_size=2, stride=2, padding=0)
        self.decoder6 = _DoubleConv(72, 24)
        self.decoder12 = _DoubleConv(36, 12)
        self.head = nn.Conv3d(12, OUTPUT_CHANNELS, kernel_size=1, bias=True)
        assert sum(p.numel() for p in self.parameters()) == EXPECTED_PARAMETERS


def build_model(seed):
    """Use the same seed offset and default Conv3d initialization as CNN54."""
    torch.manual_seed(seed + 90000)
    return PeriodicUNet()
