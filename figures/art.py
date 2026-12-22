"""Shared typography and export for original scientific plates. No image synthesis."""
from pathlib import Path
import os, sys

remote = False
import json
from figure_paths import SOURCE as ROOT, OUTPUT as FIG

SRC = ROOT / "plotted"
PRE = FIG / "previews"
os.environ.setdefault("MPLCONFIGDIR", str(FIG / "cache"))
for x in (FIG, PRE):
    x.mkdir(parents=True, exist_ok=True)


def jload(p):
    return json.loads(p.read_text(encoding="utf8"))


import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb, LogNorm
from matplotlib.patches import Polygon, Rectangle
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.ticker import MaxNLocator, ScalarFormatter, AutoMinorLocator
from matplotlib.transforms import blended_transform_factory

ink = "#1a202b"
muted = "#505a66"
faint = "#d6dbe0"
ref = "#242629"
direct = "#285593"
hier = "#ba3d20"
macro = "#c48410"
inter = "#287371"
intra = "#743869"
colorGroup = ["#242629", "#707d86", "#b43c19", "#275c9d", "#6a3d84"]
T = ["Random", "Weak", "C100", "C110", "C111"]
G = ["random", "weak", "C100", "C110", "C111"]
LC = [
    "#142d57",
    "#1d5188",
    "#4388bc",
    "#9dc4d9",
    "#e2eff3",
    "#fbf8ef",
    "#fae6cf",
    "#f8bb86",
    "#e5703e",
    "#b53121",
    "#7f1124",
]
rb = LinearSegmentedColormap.from_list("TensionContrast", LC, N=257)
heat = LinearSegmentedColormap.from_list(
    "Dens",
    ["#f7f3ed", "#e4c394", "#d48d57", "#ba5338", "#8e2a46", "#463262", "#1b2541", "#091d2b"],
    N=256,
)
mono = LinearSegmentedColormap.from_list(
    "Nominal", ["#201c3c", "#3e487d", "#447a9c", "#6badad", "#b2ce93", "#f9cf72", "#fcf1cb"]
)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.1,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.45,
        "ytick.labelsize": 7.45,
        "font.weight": "normal",
        "axes.titleweight": "normal",
        "axes.titlesize": 8.9,
        "axes.linewidth": 0.68,
        "axes.edgecolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.unicode_minus": True,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.64,
        "ytick.major.width": 0.64,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.pad": 3.3,
        "ytick.major.pad": 3.3,
        "legend.fontsize": 7.7,
        "legend.frameon": False,
        "mathtext.fontset": "stix",
        "axes.grid": False,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "pdf.compression": 9,
        "path.simplify": False,
        "lines.solid_capstyle": "round",
        "hatch.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.hashsalt": "grainweave",
    }
)
W = 7.1


def page(height=5.5, width=W):
    f = plt.figure(figsize=(width, height), dpi=135)
    f.wd, f.ht = width, height
    return f


def box(f, x, top, w, h, **kw):
    return f.add_axes([x / f.wd, 1 - (top + h) / f.ht, w / f.wd, h / f.ht], **kw)


def txt(f, x, y, s, sz=8.2, weight="normal", ha="left", va="center", col=ink, **kw):
    return f.text(
        x / f.wd, 1 - y / f.ht, s, fontsize=sz, weight=weight, ha=ha, va=va, color=col, **kw
    )


def letter(f, x, y, s, sz=10):
    return txt(f, x, y, "(" + s + ")", sz, "bold")


def segment(f, x, y, x2, y2, lw=0.5, col=faint, **kw):
    p = Line2D(
        [x / f.wd, x2 / f.wd],
        [1 - y / f.ht, 1 - y2 / f.ht],
        lw=lw,
        color=col,
        transform=f.transFigure,
        **kw,
    )
    f.add_artist(p)
    return p


def unbox(a, grid=None):
    a.spines["right"].set_visible(False)
    a.spines["top"].set_visible(False)
    if grid:
        a.set_axisbelow(True)
        a.grid(visible=True, axis=grid, color="#e1e3e7", lw=0.45)


def refline(a, y=0):
    a.axhline(y, color="#808799", lw=0.68, ls=(0, (3, 2)), zorder=0)


def load_axis(a, labels=True):
    a.set_xlim(0, 1)
    a.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    a.xaxis.set_minor_locator(AutoMinorLocator(2))
    if labels:
        a.set_xlabel("Nominal strain (%)")
    else:
        a.tick_params(labelbottom=False)


def legend_line(f, x, y, label, c, style="-", w=0.26, width=1.7, sz=8.15, marker=None):
    segment(
        f,
        x,
        y,
        x + w,
        y,
        lw=width,
        col=c,
        ls=style,
        marker=marker,
        markevery=[0] if marker else None,
        markersize=4,
    )
    txt(f, x + w + 0.066, y, label, sz)


def save(f, name, svg=True):
    src = FIG / name
    meta = {
        "Title": name.replace("_", " "),
        "Creator": "Matplotlib | Crystal plasticity",
        "CreationDate": None,
        "ModDate": None,
    }
    f.savefig(src.with_suffix(".pdf"), metadata=meta, dpi=510)
    if svg:
        f.savefig(src.with_suffix(".svg"), metadata={"Date": None}, dpi=460)
    f.savefig(src.with_suffix(".png"), dpi=490)
    f.savefig(PRE / (name + ".png"), dpi=138)
    plt.close(f)
    print("plotted", name, src.with_suffix(".pdf").stat().st_size)


def summary():
    return jload(SRC / "summary.json")


def mm(x):
    return np.asarray(x, dtype=float)


def short(x, n=2):
    return ("%.*f" % (n, x)).replace("-", "−")


def pretty(m):
    return "{:.1f}".format(m).replace("-", "−")
