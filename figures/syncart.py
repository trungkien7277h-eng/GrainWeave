"""Shared typography and export for original scientific plates. No image synthesis."""
from pathlib import Path
import os, sys

remote = False
import json
from figure_paths import SOURCE, OUTPUT as FIG

ROOT = Path(__file__).resolve().parent
SRC = SOURCE / "plotted"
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
    src = FIG / (("fig_" if remote else "") + name)
    meta = {
        "Title": name.replace("_", " "),
        "Creator": "Matplotlib | Crystal plasticity",
        "CreationDate": None,
        "ModDate": None,
    }
    f.savefig(src.with_suffix(".pdf"), metadata=meta, dpi=510)
    if svg:
        f.savefig(src.with_suffix(".svg"), metadata={"Date": None}, dpi=460)
    if not remote:
        f.savefig(PRE / (name + ".png"), dpi=145)
    plt.close(f)
    print("plotted", name, src.with_suffix(".pdf").stat().st_size)


def summary():
    return jload(SRC / "summary.json")


def mm(x):
    return np.asarray(x, dtype=float)


def short(x, n=2):
    return ("%.*f" % (n, x)).replace("-", "−")


CNN = "#315783"
FNO = "#B45321"
GV = "#006665"
ref = "#222831"
ink2 = "#192930"
mc = [GV, CNN, FNO]
lab = ["G–V", "CNN", "FNO"]
marks = ["s", "o", "^"]
sty = ["-", "--", (0, (4, 1.7, 1, 1.7))]
tones = ["#933c23", "#d68a63", "#f7e4d9", "#f7f9fa", "#d4ebe9", "#54a199", "#005b59"]
cmDelta = LinearSegmentedColormap.from_list("paired", tones, N=501)


def matrix(f, top, vals, ht=0.286, scale=0.65, lft=1.385, sz=7.42, head=True):
    # Interleave two baseline contrasts at each texture centre. A single scale covers the signed values.
    xs = np.asarray(vals).reshape(6, 9)
    w = (7.026 - lft) / 9
    if head:
        txt(f, 0.055, top - 0.157, "Texture", 7.24, "bold", col=muted)
        txt(f, 0.778, top - 0.157, "Ref.", 7.24, "bold", col=muted)
        for j in range(9):
            txt(
                f,
                lft + w * (j + 0.5),
                top - 0.157,
                r"$P_{%d%d}$" % (j // 3 + 1, j % 3 + 1),
                8.56,
                ha="center",
            )
    a = box(f, lft, top, 9 * w, 6 * ht)
    a.set(xlim=(0, 9), ylim=(6, 0))
    a.axis("off")
    for i in range(6):
        ym = top + ht * (i + 0.5)
        if i % 2 == 0:
            txt(f, 0.063, ym + ht * 0.5, G[2 + i // 2], 7.63, "bold", col=colorGroup[2 + i // 2])
        txt(f, 0.785, ym, ["CNN", "FNO"][i % 2], 7.35, "bold", col=[CNN, FNO][i % 2])
        for j in range(9):
            x = xs[i, j]
            shade = cmDelta(0.5 + 0.5 * np.sign(x) * (abs(x) / scale) ** 0.72)
            a.add_patch(Rectangle((j + 0.006, i + 0.012), 0.988, 0.976, fc=shade, lw=0))
            light = np.dot(shade[:3], [0.2126, 0.7152, 0.0722])
            s = short(x if abs(x) >= 0.0005 else 0.0, 3)
            a.text(
                j + 0.5,
                i + 0.5,
                s,
                fontsize=sz,
                ha="center",
                va="center",
                weight="bold" if abs(x) >= scale * 0.55 else "normal",
                color="white" if light < 0.57 else ink,
            )
    for i in [0, 2, 4, 6]:
        segment(f, 0.045, top + i * ht, 7.034, top + i * ht, 0.51, "#a9b9bf")
    return a
