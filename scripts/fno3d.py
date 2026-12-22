"""Periodic 3-D FNO for the existing direct-field interface. No positional channels.
The real orthonormal basis is only an implementation of the truncated DFT.
Retain the cube [-4,4]^3. No Nyquist plane occurs on any grid in this study.
"""
import itertools, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

GRIDS = (12, 16, 18)
WIDTH = 16
RADIUS = 4
DEPTH = 4
HIDDEN = 64
K = np.asarray(
    [k for k in itertools.product(range(-RADIUS, RADIUS + 1), repeat=3) if k >= (0, 0, 0)],
    dtype=np.int64,
)
HALF = len(K)
NCOEF = 2 * HALF - 1
assert tuple(K[0]) == (0, 0, 0) and NCOEF == 729 and 2 * RADIUS < min(GRIDS)
NPARAM = (
    (82 + 1) * WIDTH
    + DEPTH * (NCOEF * WIDTH**2 + (WIDTH + 1) * WIDTH)
    + (WIDTH + 1) * HIDDEN
    + (HIDDEN + 1) * 18
)


def basis(n):
    xyz = np.indices((n, n, n)).reshape(3, -1)
    phase = (2 * np.pi / n) * (K @ xyz)
    B = math.sqrt(2 / n**3) * np.concatenate([np.cos(phase), np.sin(phase)])
    B[0] = 1 / math.sqrt(n**3)
    assert not B[HALF].any()
    return torch.from_numpy(B.astype(np.float32))


class Spectral(nn.Module):
    def __init__(self):
        super().__init__()
        self.real = nn.Parameter(torch.empty(HALF, WIDTH, WIDTH))
        self.imag = nn.Parameter(torch.empty(HALF - 1, WIDTH, WIDTH))
        self.register_buffer("z", torch.zeros((1, WIDTH, WIDTH)), persistent=False)
        with torch.no_grad():
            a = 1 / math.sqrt(2 * WIDTH)
            self.real.uniform_(-a, a)
            self.imag.uniform_(-a, a)
            self.real[0].uniform_(-1 / math.sqrt(WIDTH), 1 / math.sqrt(WIDTH))

    def forward(self, x, B):
        b, v, c = x.shape
        # u=cosine coefficient, w=sine coefficient. The complex coefficient is proportional to u-iw.
        c0 = x.transpose(1, 2).contiguous().reshape(b * c, v) @ B.t()
        pair = c0.reshape(b, c, 2, HALF).permute(3, 0, 2, 1).contiguous().reshape(HALF, b, 2 * c)
        im = torch.cat((self.z, self.imag), dim=0)
        # For a row vector (u, w) on the left, return (uR+wI, wR-uI).
        kernel = torch.cat(
            [torch.cat([self.real, -im], dim=2), torch.cat([im, self.real], dim=2)], dim=1
        )
        h = torch.bmm(pair, kernel)
        h = h.reshape(HALF, b, 2, c).permute(1, 3, 2, 0).contiguous().reshape(b * c, 2 * HALF)
        return (h @ B).reshape(b, c, v).transpose(1, 2).contiguous()


class FNO3d(nn.Module):
    def __init__(self):
        super().__init__()
        self.lift = nn.Linear(82, WIDTH)
        self.spectral = nn.ModuleList([Spectral() for _ in range(DEPTH)])
        self.point = nn.ModuleList([nn.Linear(WIDTH, WIDTH) for _ in range(DEPTH)])
        self.head = nn.Sequential(nn.Linear(WIDTH, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, 18))
        for n in GRIDS:
            self.register_buffer("modes" + str(n), basis(n), persistent=False)
        assert sum(p.numel() for p in self.parameters()) == NPARAM

    def forward(self, x):
        b, c, n, m, q = x.shape
        assert c == 82 and n == m == q and n in GRIDS
        B = getattr(self, "modes" + str(n))
        y = self.lift(x.permute(0, 2, 3, 4, 1).contiguous().reshape(b, n**3, c))
        for j, (freq, local) in enumerate(zip(self.spectral, self.point)):
            y = freq(y, B) + local(y)
            if j + 1 < DEPTH:
                y = F.gelu(y)
        return self.head(y).reshape(b, n, n, n, 18).permute(0, 4, 1, 2, 3).contiguous()
