from art import *
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

s = summary()
cur = s["summaries"]
ep = np.array(s["index"]) / 640


def mechanics():
    f = page(5.75)
    bn = jload(SRC / "bands.json")
    strength = jload(SRC / "uniaxial.json")
    xpos = [0.61, 4.138]
    ax = []
    for j, t in enumerate(
        [
            "Tensile response",
            "Grain-to-grain stress variation",
            "Stress variation within grains",
            "Changes in grain load ordering",
        ]
    ):
        x = xpos[j % 2]
        y = 0.566 + (j // 2) * 2.636
        a = box(f, x, y + 0.247, 2.814, 1.766)
        ax.append(a)
        letter(f, x - 0.581, y, chr(97 + j))
        txt(f, x - 0.247, y, t, 8.72, "bold")
        unbox(a, "y")
        load_axis(a)
    styles = ["-", (0, (2.5, 1.4)), "-", (0, (5, 1.25)), "-"]
    for j, (t, c) in enumerate(zip(T, colorGroup)):
        legend_line(
            f,
            [0.63, 1.968, 3.115, 4.38, 5.63][j],
            0.159,
            t,
            c,
            styles[j],
            w=0.284,
            width=1.58,
            sz=8,
        )
    for j, g in enumerate(G):
        x = cur["common10_" + g]["curves"]
        b = bn["common"][g]
        for i, v, bounds in [
            (0, x["macro11"], b["macro"]),
            (1, x["truth_rms11"][3], b["rms"][0]),
            (2, x["truth_rms11"][4], b["rms"][1]),
        ]:
            a = ax[i]
            q = mm(bounds)
            a.fill_between(ep, *q.T, color=colorGroup[j], lw=0, alpha=0.125)
            a.plot(ep, v, lw=1.39, ls=styles[j], c=colorGroup[j])
    ax[0].set(ylim=(0, 120), yticks=[0, 30, 60, 90, 120], ylabel=r"$\bar{P}_{11}$  (MPa)")
    ax[1].set(
        ylim=(0, 13.1),
        yticks=[0, 3, 6, 9, 12],
        ylabel=r"RMS of  $\bar{P}_{11,g}-\bar{P}_{11}$  (MPa)",
    )
    ax[2].set(ylim=(0, 15.8), yticks=[0, 3, 6, 9, 12, 15], ylabel=r"RMS of  $\delta P_{11}$  (MPa)")
    from partition_plate import rank

    rank(ax[3], ep, styles)
    for l, t in [(ax[0], "12 cells × 5 textures"), (ax[3], "36 cells × 3 centres")]:
        l.text(
            0.98,
            0.059,
            t,
            ha="right",
            va="bottom",
            transform=l.transAxes,
            fontsize=7.0,
            color=muted,
        )
    save(f, "Fig02_Tensile_response")


from sync_panels_a import parity
