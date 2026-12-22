"""Quantitative panels in Fig. 8. Panel c uses a private spatial field."""
from syncart import *

pr = jload(SRC / "comparison_partition.json")


def plate8():
    info = jload(SRC / "transverse.json")["groups"]
    sm = summary()
    x = mm(sm["index"]) / 640
    f = page(5.203)
    for i, tit in enumerate(["Lateral contraction", "Stress contrast between grains"]):
        x0 = 0.034 + 3.56 * i
        letter(f, x0, 0.121, chr(97 + i))
        txt(f, x0 + 0.355, 0.121, tit, 8.95, "bold")
    colors = colorGroup[2:]
    for j, gname in enumerate(G[2:]):
        txt(f, 1.061 + j * 0.941, 0.444, gname, 8.14, "bold", col=colors[j], ha="center")
    aa = box(f, 0.631, 0.77, 2.694, 1.555)
    ab = box(f, 4.123, 0.77, 2.80, 1.555)
    for z in [aa, ab]:
        unbox(z, "y")
        load_axis(z)
    for i, gname in enumerate(G[2:]):
        fc = mm(info[gname]["meanF"])
        rms = mm(info[gname]["rms_reference"])
        for j, ls in enumerate(["-", (0, (3, 1.65))]):
            aa.plot(x, -fc[:, j + 1], c=colors[i], lw=1.48 - i * 0.06, ls=ls)
            ab.plot(x, rms[3, :, [4, 8][j]], ls=ls, c=colors[i], lw=1.31)
    aa.set(
        ylabel=r"$100(1-\bar{F}_{ii})$  (%)", ylim=(-0.035, 1.02), yticks=[0, 0.25, 0.50, 0.75, 1]
    )
    ab.set(
        ylabel=r"RMS of $\bar{P}_{ii,g}-\bar{P}_{ii}$ (MPa)", ylim=(0, 9.6), yticks=[0, 2, 4, 6, 8]
    )

    legend_line(f, 4.156, 0.445, r"$i=2$", ink, w=0.243, width=1.25)
    legend_line(f, 5.493, 0.445, r"$i=3$", ink, w=0.243, width=1.25, style=(0, (3, 1.65)))
    letter(f, 0.034, 3.036, "d")
    txt(f, 0.383, 3.036, "Contributions to the change in intergranular MSE", 8.73, "bold")
    txt(f, 7.002, 3.036, "Baseline − G–V  (MPa²)", 8.22, ha="right")
    elems = np.array([mm(pr["components"][k]["x"])[:, 3] for k in G[2:]])
    matrix(f, 3.459, elems, ht=0.278, scale=0.65, sz=7.40)
    save(f, "Fig08_abd")


if __name__ == "__main__":
    plate8()
