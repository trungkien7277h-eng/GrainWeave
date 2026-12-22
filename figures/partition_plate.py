"""Equal-load and equal-extension comparisons and rank reversals on matched maps."""
from art import *


def rank(a, ep, styles):
    q = jload(SRC / "lateral.json")
    b = jload(SRC / "mechanics.json")
    assert np.allclose(q["strain_percent"], ep)
    for j, g in enumerate(G[2:]):
        y = mm(q["groups"][g]["reversal"][0]) * 100.0
        a.plot(ep[5:], y[5:], c=colorGroup[j + 2], ls=styles[j + 2], lw=1.55)
        final = mm(b["groups"][g]["axial_order_reversal"][0][-1]) * 100
        assert np.isclose(y[-1], final[0])
        a.errorbar(
            0.989,
            *[final[0]],
            yerr=[[final[0] - final[1]], [final[2] - final[0]]],
            capsize=2.0,
            capthick=0.8,
            color=colorGroup[j + 2],
            lw=1.1,
            clip_on=False,
        )
        a.annotate(
            f"{y[-1]:.1f}%",
            xy=(0.88, y[-1]),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.37,
            color=colorGroup[j + 2],
        )
    a.set(ylim=(0, 95), yticks=[0, 20, 40, 60, 80], ylabel="Reversed grain pairs (%)")


def common():
    t = jload(SRC / "lateral.json")
    m = jload(SRC / "mechanics.json")
    ep = mm(t["strain_percent"])
    f = page(5.97)
    styles = ["-", (0, (4.3, 1.8)), "-"]
    for j, (key, c) in enumerate(zip(G[2:], colorGroup[2:])):
        legend_line(
            f, [1.90, 3.27, 4.65][j], 0.168, key, c, styles[j], w=0.302, width=1.56, sz=8.15
        )
    for i in range(4):
        k = i // 2
        h = i % 2
        y = 0.554 + k * 2.72
        x = [0.63, 4.171][h]
        letter(f, x - 0.590, y, chr(97 + i))
        txt(
            f, x - 0.26, y, ["At the same tensile stress", "At the same extension"][h], 8.85, "bold"
        )
        a = box(f, x, y + 0.263, 2.738, 1.82)
        unbox(a, "y")
        field = ["W11", "BT"][k]
        a.set_ylabel(
            [r"RMS of  $W_{11}$  (MPa)", r"Transverse contrast  $B_{\perp}$  (MPa)"][k],
            fontsize=8.3,
        )
        for j, (g, c) in enumerate(zip(G[2:], colorGroup[2:])):
            src = m["groups"][g]
            if h == 0:
                x1 = mm(m["knots_MPa"])
                y1, lb, ub = mm(src["same_load"][field]).T
                a.errorbar(
                    x1,
                    y1,
                    yerr=[y1 - lb, ub - y1],
                    color=c,
                    marker=["o", "s", "^"][j],
                    markersize=3.9,
                    mfc="white",
                    mec=c,
                    lw=1.28,
                    ls=styles[j],
                    elinewidth=0.74,
                    capsize=2.3,
                    capthick=0.72,
                    zorder=3,
                )
            else:
                x1 = ep
                y1 = mm(t["groups"][g][field.lower()])
                a.plot(x1, y1, ls=styles[j], c=c, lw=1.45)
                v, lb, ub = mm(src["same_extension"][field]).T
                assert np.allclose(x1[[5, 10, 16, 20, 32, 44, 64]], m["e_percent"]) and np.allclose(
                    y1[[5, 10, 16, 20, 32, 44, 64]], v
                )
                a.errorbar(
                    [1],
                    [v[-1]],
                    yerr=[[v[-1] - lb[-1]], [ub[-1] - v[-1]]],
                    color=c,
                    marker=["o", "s", "^"][j],
                    markersize=3.2,
                    capthick=0.8,
                    capsize=2.5,
                    lw=0.91,
                    clip_on=False,
                )
        if h == 0:
            a.set(
                xlim=(15, 74),
                xticks=[20, 40, 60, 70],
                xlabel=r"Nominal stress  $\bar{P}_{11}$  (MPa)",
            )
            if k == 0:
                a.set(ylim=(0, 0.7), yticks=[0, 0.2, 0.4, 0.6])
            else:
                a.set(ylim=(0, 1.29), yticks=[0, 0.3, 0.6, 0.9, 1.2])
        else:
            load_axis(a)
            if k == 0:
                a.set(ylim=(0, 6.98), yticks=[0, 2, 4, 6])
            else:
                a.set(ylim=(0, 12.05), yticks=[0, 3, 6, 9, 12])
            a.set_xlim(0, 1.033)
    save(f, "FigS13_Stress_and_extension")


if __name__ == "__main__":
    common()
