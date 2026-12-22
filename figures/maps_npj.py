"""Plot utilities for the grain-state comparison."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib import cm
import numpy as np, csv, os
from pathlib import Path as P
from figure_paths import SOURCE as root, OUTPUT as F

F.mkdir(exist_ok=True, parents=True)
tags = ["C100", "C110", "C111"]
ink = "#192930"
edge = "#495D67"
grid = "#D3DEE2"
teal = "#006665"
clay = "#B05120"
blue = "#325582"
violet = "#754781"
neutral = "#676C80"
names = ["CNN", "FNO", "G–V"]
cols = [blue, clay, teal]
symbols = ["o", "^", "s"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8,
        "text.color": ink,
        "axes.edgecolor": edge,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.linewidth": 0.62,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 2.7,
        "ytick.major.pad": 2.5,
        "axes.unicode_minus": True,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "lines.solid_capstyle": "round",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "grainstate12",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 8,
    }
)


def write(fig, name):
    fig.savefig(F / (name + ".pdf"), metadata={"Title": name, "CreationDate": None})
    fig.savefig(F / (name + ".svg"), metadata={"Title": name, "Date": None})


def place(fig, x, y, w, h):
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def txt(fig, x, y, s, sz=8, ha="left", bold=False, c=ink, **kw):
    W, H = fig.get_size_inches()
    return fig.text(
        x / W,
        1 - y / H,
        s,
        fontsize=sz,
        ha=ha,
        va="center",
        color=c,
        fontweight="bold" if bold else "normal",
        **kw,
    )


def letter(fig, x, y, v):
    return txt(fig, x, y, v, 11.4, bold=True)
