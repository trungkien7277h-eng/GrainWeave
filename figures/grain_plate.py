"""Plot the measured contribution of voxel reconstruction. Requires the grouped CSV tables only."""
from art import *
import csv


def read_table(n):
    p = next(SRC.parent.glob(n + "_*.csv"))
    with p.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def correction():
    data = read_table("17")
    totals = {x["group"]: x for x in read_table("16") if x["fit"] == "pooled"}
    mean = "#315284"
    oracle = "#282b2c"
    gv = hier
    f = page(5.28)
    legend_line(f, 0.42, 0.12, "Predicted grain means", mean, "-", 0.245, 1.6, 8.1)
    legend_line(f, 3.0, 0.12, "CP grain means", oracle, (0, (3, 1.6)), 0.24, 1.3, 8.1)
    legend_line(f, 5.31, 0.12, "G–V field", gv, "-", 0.245, 1.65, 8.1)
    for j, key in enumerate(["C100", "C110", "C111"]):
        x0 = 0.535 + j * 2.36
        a = box(f, x0, 0.69, 1.76, 1.44)
        letter(f, x0 - 0.49, 0.452, "abc"[j], 9.4)
        txt(f, x0 + 0.815, 0.451, key, 8.9, "bold", ha="center")
        rows = [u for u in data if u["group"] == "paired_" + key]
        assert len(rows) == 65
        get = lambda k: np.asarray([float(t[k]) for t in rows])
        x = get("progress")
        a.fill_between(x, get("GV_grain_only"), get("GV_full"), color="#e3e9ec", lw=0)
        a.plot(x, get("GV_grain_only"), lw=1.45, c=mean)
        a.plot(x, get("GV_full"), lw=1.52, c=gv)
        a.plot(x, get("CP_grain_only"), lw=1.23, ls=(0, (3, 1.6)), c=oracle)
        a.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1.0"])
        a.set_yticks([0, 1, 2, 3] if j == 0 else np.arange(0, 26, 5))
        a.set_ylim(0, [3.1, 26.5, 26.5][j])
        a.set_xlim(0, 1.01)
        a.tick_params(labelsize=7.25)
        unbox(a, "y")
        if j == 0:
            a.set_ylabel("Full-field MSE (MPa²)", fontsize=8.25)
    txt(f, 3.69, 2.49, "Nominal tensile strain (%)", 8.4, ha="center")
    segment(f, 0.03, 2.72, 7.04, 2.72, col="#c0c9cf", lw=0.6)
    letter(f, 0.03, 2.968, "d", 9.6)
    txt(f, 0.39, 2.978, "Effect of the voxel reconstruction", 8.55, "bold")
    letter(f, 3.62, 2.968, "e", 9.6)
    txt(f, 4.0, 2.978, "Contributions to the stress error", 8.55, "bold")
    key = ["random", "weak", "C100", "C110", "C111"]
    val = lambda col: np.array([float(totals[k][col]) for k in key])
    y = np.arange(5)
    a = box(f, 0.69, 3.45, 2.55, 1.335)
    txt(f, 0.69, 3.216, "Relative to predicted grain means", 7.75, col=muted)
    g = val("gain_vs_predicted_broadcast_pct")
    a.errorbar(
        g,
        y,
        xerr=[g - val("low"), val("high") - g],
        fmt="o",
        color=gv,
        lw=1.25,
        capsize=2.6,
        ms=4.6,
        mec=gv,
        mew=0.65,
    )
    for i, p in enumerate(g):
        a.text(val("high")[i] + 1.40, i, f"{p:.1f}", ha="left", va="center", fontsize=7.7)
    a.set_xticks([20, 25, 30, 35, 40, 45, 50])
    a.set_xlim(20, 51)
    a.set_yticks(y, T)
    a.set_ylim(4.58, -0.55)
    a.set_xlabel("Reduction in full-field MSE (%)", fontsize=8)
    unbox(a, "x")
    a.tick_params(axis="y", length=0, pad=5)
    b = box(f, 4.28, 3.45, 2.68, 1.335)
    cut = val("saved_W_pct")
    tax = 100 * val("GV_grain_error") / val("CP_grain_only")
    axcol = "#147068"
    pcol = "#a85523"
    for h in range(5):
        b.hlines(h, min(tax[h], cut[h]), max(tax[h], cut[h]), lw=1.35, color="#a3afb6", zorder=2)
    b.plot(cut, y - 0.161, marker="o", ls="none", c=axcol, ms=5.25, mec="white", mew=0.6, zorder=4)
    b.plot(tax, y + 0.161, marker="s", ls="none", c=pcol, ms=5.1, mec="white", mew=0.6, zorder=4)
    b.set_yticks(y, T)
    b.set_ylim(4.58, -0.55)
    b.set_xlim(0, 60)
    b.set_xticks(np.arange(0, 61, 10))
    b.set_xlabel("Fraction of CP intragranular variance (%)", fontsize=8)
    b.tick_params(axis="y", length=0, pad=5)
    unbox(b, "x")
    for x, label, marker, co in [
        (3.96, "Local MSE removed", "o", axcol),
        (5.64, "Grain-mean MSE", "s", pcol),
    ]:
        f.add_artist(
            Line2D(
                [x / f.wd],
                [1 - 3.217 / f.ht],
                marker=marker,
                linestyle="none",
                markersize=4.8,
                color=co,
                transform=f.transFigure,
            )
        )
        txt(f, x + 0.087, 3.217, label, 7.5)
    save(f, "FigS16_Grain_reconstruction")


if __name__ == "__main__":
    correction()
