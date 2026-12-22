"""Attribution, spatial fidelity, change of training recipe."""
from art import *
from matplotlib.patches import FancyArrowPatch

s = summary()
main = s["summaries"]
r = jload(SRC / "robust.json")["results"]
sp = jload(SRC / "spatial.json")["series"]
bn = jload(SRC / "bands.json")
ep = mm(s["index"]) / 640
orders = ["800_scratch", "928_scratch", "800_ft", "928_ft"]
tags = ["800, full training", "928, full training", "800, fine-tuning", "928, fine-tuning"]
scale_labels = ["Cell mean", "Between grains", "Within grains"]
scale_colors = [macro, inter, intra]


def dotci(a, x, y, lo, hi, color, marker="o", ms=4.7, fill=True, horiz=True, line=1.1, z=3):
    q = dict(
        ecolor=color,
        elinewidth=line,
        capsize=2.1,
        color=color,
        mfc=color if fill else "white",
        mec=color,
        fmt=marker,
        ms=ms,
        markeredgewidth=0.96,
        zorder=z,
    )
    if horiz:
        a.errorbar(x, y, xerr=[[x - lo], [hi - x]], **q)
    else:
        a.errorbar(x, y, yerr=[[y - lo], [hi - y]], **q)


from sync_panels_b import parts as contribution, fidelity as local


def protocols():
    f = page(4.97)
    txt(f, 0.051, 0.17, "MSE reduction", 8.12, "bold")
    txt(f, 0.051, 0.375, "relative to CNN", 7.98, col=muted)
    for i, t in enumerate(["Complete stress field", "Within-grain fluctuation"]):
        x = 1.536 + 2.776 * i
        letter(f, x, 0.16, chr(97 + i))
        txt(f, x + 0.34, 0.16, t, 8.79, "bold")
        a = box(f, x, 0.616, 2.504, 1.372)
        vals = mm([[r[o][g]["original"]["rel"][[0, 4][i]] for g in G[2:]] for o in orders])
        a.imshow(vals, cmap=rb.reversed(), vmin=-55, vmax=55, interpolation="none", aspect="auto")
        for j, k in np.ndindex(vals.shape):
            v = vals[j, k]
            a.text(
                k,
                j,
                short(v, 1) + "%",
                va="center",
                ha="center",
                color="white" if v >= 32 else ink,
                fontsize=8.11,
                weight="bold" if v >= 32 else "normal",
            )
        a.set_xticks([0, 1, 2], T[2:])
        a.xaxis.tick_top()
        if i == 0:
            a.set_yticks(range(4), tags)
        else:
            a.set_yticks([])
        a.tick_params(axis="both", length=0, pad=3)
        for spine in a.spines.values():
            spine.set_visible(False)
        for j in [0, 1]:
            a.axvline(j + 0.5, color="white", lw=1)
        for j in [0, 1, 2]:
            a.axhline(j + 0.5, color="white", lw=2.7 if j == 1 else 1.0)
    letter(f, 0.03, 2.343, "c")
    txt(f, 0.367, 2.343, "Full-field MSE after training from scratch", 8.79, "bold")
    legend_line(f, 4.007, 2.342, "Direct CNN", direct, width=1.4, style="--", marker="s", sz=7.6)
    legend_line(f, 5.237, 2.342, "Grain-conditioned", hier, width=1.45, marker="o", sz=7.6)
    for j, g in enumerate(G[2:]):
        x = 0.672 + j * 2.234
        a = box(f, x, 2.907, 1.687, 1.452)
        unbox(a, "y")
        txt(f, x + 0.842, 2.69, g, 8.71, "bold", ha="center", col=colorGroup[j + 2])
        lims = [(0.68, 2.64), (4.3, 9.3), (6.0, 12.7)][j]
        a.set(ylim=lims, xlim=(-0.48, 1.48))
        for h in [1, 0]:
            y = [r[o][g]["original"]["mse"][h][0] for o in orders[:2]]
            a.plot(
                [0, 1],
                y,
                color=[hier, direct][h],
                marker=["o", "s"][h],
                ls=["-", "--"][h],
                mfc=[hier, "white"][h],
                ms=5,
                mew=0.95,
                lw=1.3,
            )
            for k, v in enumerate(y):
                a.annotate(
                    f"{v:.2f}",
                    (k, v),
                    xytext=(0, 5.4 if h else -6),
                    textcoords="offset points",
                    ha="center",
                    va="bottom" if h else "top",
                    fontsize=7.14,
                    color=[hier, direct][h],
                )
        a.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        a.set_xticks([0, 1], ["800", "928"])
        if j == 0:
            a.set_ylabel("Full-field MSE (MPa²)")
    txt(f, 3.792, 4.836, "Training trajectories", 8.45, ha="center")
    save(f, "FigS10_Training_regimes")


if __name__ == "__main__":
    for arg in sys.argv[1:] or ["contribution", "local", "protocols"]:
        globals()[arg]()
