"""Reproduce the numerical panels of Figs. 4 and 6 without the field arrays."""
from effect_plot import *


def agreement():
    rows = readagg("Spatial_comparison_800")
    fig = plt.figure(figsize=(7.10, 2.01))
    vals = [
        ("amplitude", "RMS amplitude ratio, $A$", (0.50, 0.91), [0.5, 0.6, 0.7, 0.8, 0.9]),
        ("rho", r"Pattern alignment, $\rho$", (0.10, 0.80), [0.1, 0.3, 0.5, 0.7]),
        ("top5_overlap", "Upper 5% overlap (%)", (0, 60), [0, 15, 30, 45, 60]),
    ]
    for jj, (col, lab, xlim, ts) in enumerate(vals):
        x = 0.574 + jj * 2.222
        letter(fig, x - (0.554 if not jj else 0.227), 0.186, "bcd"[jj])
        txt(fig, x + 0.918, 0.195, lab, 8.3, "center", True)
        ax = place(fig, x, 0.395, 1.905, 1.003)
        for q in range(0, 3, 2):
            ax.axhspan(q - 0.46, q + 0.46, color="#F1F5F5", lw=0, zorder=-1)
        ax.set(xlim=xlim, xticks=ts, yticks=range(3), ylim=(2.5, -0.5))
        ax.set_yticklabels(tags if not jj else [""] * 3)
        ax.tick_params(axis="y", length=0, pad=4, labelsize=8.1)
        ax.tick_params(axis="x", labelsize=7.45)
        ax.grid(axis="x", linewidth=0.5, color=grid, zorder=0)
        for ii, k in enumerate(tags):
            for mm, name in enumerate(["CNN", "FNO", "GV"]):
                row = [a for a in rows if a["group"] == "paired_" + k and a["model"] == name]
                assert len(row) == 4
                pooled = next(a for a in row if a["fit"] == "pooled")
                v = float(pooled[col]) * (100 if jj == 2 else 1)
                each = [
                    float(a[col]) * (100 if jj == 2 else 1) for a in row if a["fit"] != "pooled"
                ]
                y = ii + (mm - 1) * 0.248
                ax.plot([min(each), max(each)], [y, y], lw=1.3, c=cols[mm], zorder=2)
                for b in [min(each), max(each)]:
                    ax.plot([b, b], [y - 0.075, y + 0.075], lw=0.75, c=cols[mm], zorder=2)
                ax.scatter(
                    [v],
                    [y],
                    s=19,
                    marker=symbols[mm],
                    facecolor=cols[mm],
                    edgecolor="white",
                    linewidth=0.45,
                    zorder=3,
                )
    for j, m in enumerate(["Direct CNN", "3D FNO", "Grain–voxel"]):
        a = 1.58 + j * 1.467
        fig.add_artist(
            Line2D(
                [a / 7.10],
                [1 - 1.839 / 2.01],
                marker=symbols[j],
                ms=4.8,
                linestyle="none",
                c=cols[j],
                transform=fig.transFigure,
            )
        )
        txt(fig, a + 0.127, 1.841, m, 8.25, c=cols[j], bold=j == 2)
    write(fig, "Fig04_bcd")
    plt.close(fig)


def high_sites():
    pop = readagg("peak_population")
    fig = plt.figure(figsize=(7.10, 2.79))
    head(fig, 0.015, 0.176, "b", "Sites outside the leading grain")
    head(fig, 3.31, 0.176, "c", "Recovery of high tensile stresses")
    order = ["random", "weak", *tags, "all"]
    sel = [next(a for a in pop if a["group"] == q) for q in order]
    a = place(fig, 0.698, 0.571, 2.315, 1.725)
    b = place(fig, 3.995, 0.571, 2.923, 1.725)
    for p in [a, b]:
        clean(p)
        p.axhspan(4.525, 5.50, color="#E8F2F0", lw=0, zorder=-1)
        p.set(ylim=(5.55, -0.52), yticks=range(6))
        p.tick_params(axis="y", length=0, pad=3.3, labelsize=7.75)
        p.set_yticklabels(["Random", "Weak", *tags, "All"])
        p.get_yticklabels()[-1].set_weight("bold")
        p.spines["left"].set_visible(False)

    def draw(ax, what, jitter, c, m):
        point, lo, hi = [np.array([float(x[what + y]) for x in sel]) for y in ["", "_lo", "_hi"]]
        ax.errorbar(
            point,
            np.arange(6) + jitter,
            xerr=[point - lo, hi - point],
            fmt=m,
            ms=4,
            ls="none",
            capsize=1.7,
            color=c,
            lw=1.04,
            mec="white",
            mew=0.48,
            elinewidth=1,
            zorder=3,
        )

    draw(a, "outside_pct", 0, ink, "D")
    a.set(xlim=(0, 100), xticks=[0, 20, 40, 60, 80, 100])
    a.set_xlabel("Fraction of CP upper 5% (%)", fontsize=8.1, labelpad=3.6)
    for j, h in enumerate(["CNN", "FNO", "GV"]):
        draw(b, h, (j - 1) * 0.257, cols[j], symbols[j])
    b.set(xlim=(0, 65), xticks=[0, 15, 30, 45, 60])
    b.set_xlabel("Overlap with CP upper 5% (%)", fontsize=8.1, labelpad=3.6)
    b.legend(
        handles=[
            Line2D([], [], ms=4.25, ls="none", color=cols[j], marker=symbols[j], label=n)
            for j, n in enumerate(names)
        ],
        loc="lower center",
        bbox_to_anchor=(0.49, 1.004),
        ncol=3,
        fontsize=7.95,
        frameon=False,
        handlelength=1.23,
        handletextpad=0.28,
        columnspacing=1.63,
        borderaxespad=0,
    )
    txt(fig, 1.824, 0.425, "Grain ranked by mean axial stress", 7.76, "center", c=edge)
    write(fig, "Fig06_bc")
    plt.close(fig)


if __name__ == "__main__":
    agreement()
    high_sites()
