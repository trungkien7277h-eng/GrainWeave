"""Supplementary figures and transfer of already rendered server plates."""
from art import *
from plates_B import dotci


s = summary()
cur = s["summaries"]
q = jload(SRC / "coverage.json")["plans"]
ep = mm(s["index"]) / 640
ro = jload(SRC / "robust.json")["results"]
from sync_panels_a import validation, ordering as traces, tensor


def old():
    x = jload(SRC / "ten_grain.json")
    f = page(5.395)
    labs = ["Direct CNN", "CNN + grain loss", "3D U-Net", "Grain-conditioned"]
    colors = [direct, "#4b7c8b", "#6c667d", hier]
    for j, (x0, label) in enumerate(zip([0.33, 1.914, 3.999, 5.257], labs)):
        segment(f, x0, 0.161, x0 + 0.168, 0.161, lw=4.5, col=colors[j])
        txt(f, x0 + 0.244, 0.161, label, 7.6)
    for k, g in enumerate(["random", "weak", "strong"]):
        for row, sc in enumerate(["voxel", "local"]):
            x0 = 0.641 + 2.27 * k
            y = 0.563 + 2.405 * row
            letter(f, x0 - 0.557, y, chr(97 + k + 3 * row))
            txt(f, x0 - 0.219, y, ["Random", "Weak", "C100"][k], 8.88, "bold")
            a = box(f, x0, y + 0.239, 1.82, 1.642)
            unbox(a, "y")
            for j, m in enumerate(["CNN54", "CNN39", "UNet54", "H54"]):

                def value(v):
                    return np.sqrt(v["groups"][g]["scales"][sc]["metrics"]["P9"]["MSE_MPa2"])

                ss = np.array([value(v) for v in x[m]["seeds"].values()])
                val = value(x[m]["pooled"])
                assert np.isclose(val, np.sqrt(np.mean(ss**2)))
                a.bar(
                    j,
                    val,
                    width=0.708,
                    color=colors[j],
                    alpha=0.88,
                    edgecolor=colors[j],
                    linewidth=0.3,
                )
                a.scatter(
                    j + np.array([-0.18, 0, 0.18]),
                    ss,
                    marker="o",
                    s=9.7,
                    facecolors="white",
                    edgecolor=ink,
                    linewidths=0.62,
                    zorder=3,
                )
                a.annotate(
                    f"{val:.2f}",
                    (j, max(ss)),
                    xytext=(0, 4.55),
                    textcoords="offset points",
                    size=6.95,
                    ha="center",
                    va="bottom",
                )
            a.set_ylim(0, [[9.74, 6.63, 2.48], [7.39, 5.45, 1.414]][row][k])
            a.set_xticks([])
            a.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            if k == 0:
                a.set_ylabel(["Full-field RMSE (MPa)", "Within-grain RMSE (MPa)"][row])
    txt(
        f,
        3.64,
        5.15,
        "Bars pool squared errors across three fits. Circles mark individual fits.",
        7.68,
        ha="center",
        col=muted,
    )
    save(f, "FigS11_Baselines")
