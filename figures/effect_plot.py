"""Paired effects, raw scores and scale decomposition from aggregate source tables."""
from maps_npj import *


def readagg(n):
    with next(root.glob("*_" + n + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def head(fig, x, y, lab, title):
    letter(fig, x, y, lab)
    txt(fig, x + 0.25, y, title, 9, bold=True)


def clean(a, x=True):
    a.grid(axis="x" if x else "y", color=grid, lw=0.5)
    a.set_axisbelow(True)
    a.tick_params(labelsize=7.9)


def main():
    fig = plt.figure(figsize=(7.10, 5.30))
    rows = readagg("condition_effects")
    rank = ["random", "weak", "C100", "C110", "C111", "all"]
    for j in [0, 1]:
        x = [0.035, 3.692][j]
        h = 0.57
        head(
            fig,
            x,
            0.112,
            "ab"[j],
            ["Intragranular stress error", "Location of large axial fluctuations"][j],
        )
        ax = place(fig, [0.652, 3.943][j], h, [2.716, 2.888][j], 1.519)
        clean(ax)
        ax.set_yticks(range(len(rank)))
        ax.set_yticklabels(
            ["Random", "Weak", "C100", "C110", "C111", "All"] if not j else [""] * len(rank)
        )
        ax.tick_params(axis="y", length=0, pad=3)
        ax.set_ylim(5.57, -0.57)
        ax.axhspan(4.53, 5.50, color="#E8F2F0", lw=0, zorder=-1)
        ax.spines["left"].set_visible(False)
        if j:
            ax.set(xlim=(-2, 13), xticks=[0, 3, 6, 9, 12])
            col = "overlap_difference_pp"
            ax.set_xlabel("Gain with grain states (percentage points)", fontsize=8.05, labelpad=3)
        else:
            ax.set(xlim=(-4, 26), xticks=[0, 5, 10, 15, 20, 25])
            col = "W_increase_pct"
            ax.set_xlabel("MSE increase with uniform input (%)", fontsize=8.05, labelpad=3)
        ax.axvline(0, c=ink, lw=0.7)
        for i, g in enumerate(rank):
            sl = [x for x in rows if x["group"] == g]
            assert len(sl) == 4
            p = next(x for x in sl if x["fit"] == "pooled")
            cc = teal if not j else blue
            val, lo, hi = [float(p[col + k]) for k in ["", "_lo", "_hi"]]
            y = i - 0.106
            ax.errorbar(
                [val],
                [y],
                xerr=[[val - lo], [hi - val]],
                elinewidth=1.26,
                capsize=2.15,
                marker="D",
                ms=4.55,
                color=cc,
                zorder=4,
            )
            for k, row in enumerate([v for v in sl if v["fit"] != "pooled"]):
                ax.scatter(
                    float(row[col]),
                    i + 0.194,
                    s=11.5,
                    marker="o^s"[k],
                    facecolor="white",
                    edgecolor=neutral,
                    lw=0.79,
                    zorder=3,
                )
        if not j:
            ax.get_yticklabels()[-1].set_weight("bold")
    leg = [
        Line2D(
            [],
            [],
            ms=4.1,
            marker="D",
            ls="-",
            lw=1.13,
            c=ink,
            label="Pooled estimate and 95% interval",
        )
    ]
    for m, n in zip("o^s", [1, 2, 3]):
        leg.append(
            Line2D(
                [],
                [],
                ms=3.7,
                marker=m,
                ls="none",
                mfc="white",
                mec=neutral,
                mew=0.8,
                label="Fit " + str(n),
            )
        )
    fig.legend(
        handles=leg,
        frameon=False,
        ncol=4,
        loc="center",
        bbox_to_anchor=(0.529, 1 - 0.344 / 5.30),
        handlelength=1.28,
        handletextpad=0.45,
        columnspacing=1.7,
        fontsize=7.8,
    )
    head(fig, 0.035, 2.816, "c", "Effect of the mechanical input")
    head(fig, 3.692, 2.816, "d", "Error contributions at 1% strain")
    curves = readagg("condition_evolution")
    tx = ["paired_C100", "C110", "C111"]
    pal = ["#B8441A", "#245E9B", "#754487"]
    a = place(fig, 0.584, 3.318, 2.683, 1.482)
    clean(a, False)
    a.set(
        xlim=(0, 1), xticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0], ylim=(-2.3, 2.1), yticks=[-2, -1, 0, 1, 2]
    )
    a.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    a.axhline(0, color=ink, lw=0.7)
    for i, g in enumerate(tx):
        xx = [v for v in curves if v["group"] == g]
        h, l, r, y = [
            np.array([float(v[p]) for v in xx])
            for p in ["extension_pct", "low", "high", "difference"]
        ]
        assert len(h) == 65 and h.max() == 1
        a.fill_between(h, l, r, color=pal[i], alpha=0.18, linewidth=0)
        a.plot(h, y, color=pal[i], lw=1.54, ls=["-", "--", "-."][i], label=tags[i])
    a.set_xlabel("Nominal strain (%)", labelpad=3, fontsize=8.3)
    a.set_ylabel(r"$\Delta$MSE (MPa$^2$)", labelpad=1, fontsize=8.25)
    a.legend(
        loc="lower center",
        bbox_to_anchor=(0.49, 1.013),
        ncol=3,
        fontsize=7.8,
        frameon=False,
        handlelength=2,
        handletextpad=0.48,
        columnspacing=0.93,
        borderaxespad=0,
    )
    d = place(fig, 4.22, 3.318, 2.689, 1.482)
    clean(d, False)
    d.set(ylim=(-2.95, 2.05), yticks=[-2, -1, 0, 1, 2], xticks=range(3), xlim=(-0.54, 2.54))
    d.set_xticklabels(tags)
    d.set_ylabel(r"$\Delta$MSE (MPa$^2$)", labelpad=1, fontsize=8.25)
    d.axhline(0, color=ink, lw=0.7)
    tab = readagg("conditioning_scales")
    sel = [
        next(v for v in tab if v["fit"] == "pooled" and v["window"] == "end" and v["group"] == g)
        for g in tx
    ]
    for i, g in enumerate(["delta_pattern", "delta_scale"]):
        d.bar(
            np.arange(3) + (i - 0.5) * 0.274,
            [float(row[g]) for row in sel],
            width=0.248,
            label=["Pattern", "Scale"][i],
            color=[teal, clay][i],
            zorder=2,
        )
    tot, lo, hi = [
        np.array([float(row["delta_error" + k]) for row in sel]) for k in ["", "_lo", "_hi"]
    ]
    d.errorbar(
        np.arange(3) + 0.308,
        tot,
        yerr=[tot - lo, hi - tot],
        fmt="D",
        ms=3.7,
        elinewidth=0.92,
        capsize=2.16,
        ls="none",
        color=ink,
        label="Total",
        zorder=3,
    )
    d.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.013),
        ncol=3,
        fontsize=7.8,
        frameon=False,
        handlelength=1.18,
        handletextpad=0.46,
        columnspacing=1.2,
        borderaxespad=0,
    )
    d.set_xlabel("Texture centre", labelpad=3, fontsize=8.25)
    write(fig, "Fig05_Conditioning")


if __name__ == "__main__":
    main()
