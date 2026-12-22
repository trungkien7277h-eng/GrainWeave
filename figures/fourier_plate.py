"""Mechanics of field errors in the same 168 simulations. Values are read only from supplied aggregate CSVs."""
from art import *
import csv


def source(n):
    p = next(SRC.parent.glob(n + "_*.csv"))
    with p.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plot():
    methods = ["CNN", "FNO", "GV"]
    colors = [direct, "#166747", hier]
    markers = ["s", "^", "o"]
    Pa = {
        (s["group"], s["quantity"]): s
        for s in source("19")
        if s["fit"] == "pooled" and s["method"] == "GV" and s["baseline"] == "FNO"
    }
    Z = {(s["group"], s["model"]): s for s in source("20") if s["fit"] == "pooled"}
    f = page(5.71)
    fmt_color = [macro, inter, intra]
    locs = [0.68, 4.255]
    titles = ["Full stress field", "Intragranular stress fluctuation"]
    for j, k in enumerate(["full", "W"]):
        x = locs[j]
        letter(f, x - 0.65, 0.149, "ab"[j], 9.4)
        txt(f, x - 0.265, 0.15, titles[j], 8.8, "bold")
        a = box(f, x, 0.418, 2.65, 1.66)
        rows = G + ["Strong".lower(), "all"]
        a.axvline(0, ls=(0, (3, 2)), color="#555b61", lw=0.85, zorder=1)
        a.axhline(4.54, color=faint, lw=0.7)
        for i, q in enumerate(rows):
            s = Pa[q, k]
            lo, g, hi = map(lambda z: float(s[z]), ("lower_pct", "percent_reduction", "upper_pct"))
            co = hier if i < 5 else ink
            a.hlines(i, lo, hi, color=co, lw=1.15, zorder=2)
            a.vlines([lo, hi], i - 0.094, i + 0.094, lw=0.95, color=co, zorder=2)
            a.plot(g, i, marker="D" if i >= 5 else "o", ms=4.2, ls="", color=co, zorder=3)
            a.text(
                max(hi + 2.7, 1.6),
                i,
                short(g, 1),
                va="center",
                ha="left",
                fontsize=7.35,
                color=co,
                weight="bold" if i >= 5 else "normal",
            )
        a.set(
            yticks=range(7),
            yticklabels=T + ["Strong", "All"],
            xlim=(-10, 82),
            ylim=(6.63, -0.63),
            xticks=[0, 20, 40, 60, 80],
        )
        a.tick_params(axis="y", length=0, pad=5)
        unbox(a)
        a.set_xlabel("MSE reduction relative to FNO (%)", fontsize=8.2)
    segment(f, 0.04, 2.658, 7.03, 2.658, col="#c0c9cf")
    for j, x in enumerate(locs):
        letter(f, x - 0.65, 2.896, "cd"[j], 9.4)
        txt(
            f,
            x - 0.265,
            2.9,
            ["Amplitude and spatial correlation", "Localisation of axial stress"][j],
            8.8,
            "bold",
        )
    for i, (x, m) in enumerate(zip([1.9, 3.51, 4.86], ["Direct CNN", "3D FNO", "G–V"])):
        f.add_artist(
            Line2D(
                [x / f.wd],
                [1 - 3.202 / f.ht],
                marker=markers[i],
                ms=5.35,
                linestyle="none",
                color=colors[i],
                transform=f.transFigure,
            )
        )
        txt(f, x + 0.106, 3.202, m, 8.1)
    # Normalised W-MSE equals one on A = 2*rho. Only the three strong texture centres are shown in c.
    a = box(f, 0.68, 3.475, 2.65, 1.744)
    r = np.linspace(0.05, 0.82, 302)
    a.fill_between(r, 2 * r, 0.92, where=2 * r < 0.92, color="#efede8", zorder=0)
    a.plot(r, 2 * r, c="#90866e", lw=0.85, ls=(0, (3, 2)), zorder=1)
    a.text(0.309, 0.750, r"$A=2\rho$", color="#6c6250", fontsize=8.65, rotation=68)
    for i, q in enumerate(G[2:]):
        xy = np.array([[float(Z[q, m]["rho"]), float(Z[q, m]["amplitude"])] for m in methods])
        order = np.argsort(xy[:, 0])
        a.plot(*xy[order].T, c="#969fa8", lw=0.82, zorder=2)
        for h, (x, y) in enumerate(xy):
            a.plot(
                x,
                y,
                marker=markers[h],
                ms=4.1 if i == 2 else 5.7,
                ls="none",
                mfc=colors[h],
                mec="white",
                mew=0.45,
                zorder=4 + h,
            )
    for x, y, s in [(0.144, 0.746, "C100"), (0.422, 0.557, "C110"), (0.544, 0.876, "C111")]:
        a.text(x, y, s, fontsize=7.7, color=ink, ha="left", va="center")
    a.set(
        xlim=(0.05, 0.82),
        ylim=(0.515, 0.925),
        xticks=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        yticks=[0.6, 0.7, 0.8, 0.9],
    )
    a.set_xlabel(r"Pattern correlation, $\rho$", fontsize=8.2)
    a.set_ylabel(r"RMS amplitude ratio, $A$", fontsize=8.2)
    unbox(a)
    b = box(f, 4.27, 3.475, 2.65, 1.744)
    for i, q in enumerate(G):
        overlap = [100 * float(Z[q, m]["top5_overlap"]) for m in methods]
        b.hlines(i, min(overlap), max(overlap), lw=0.93, color="#acb8be", zorder=2)
        for h, v in enumerate(overlap):
            b.plot(
                v,
                i + 0.245 * (h - 1),
                marker=markers[h],
                ms=5.3,
                mfc=colors[h],
                mec="white",
                mew=0.48,
                ls="",
                zorder=3,
            )
    b.set(xlim=(0, 60), xticks=range(0, 61, 10), ylim=(4.53, -0.58), yticks=range(5), yticklabels=T)
    b.tick_params(axis="y", length=0, pad=4)
    unbox(b, "x")
    b.set_xlabel("Overlap of the upper 5% of voxels (%)", fontsize=8.16)
    save(f, "FigS18_Fourier_comparison")


if __name__ == "__main__":
    plot()
