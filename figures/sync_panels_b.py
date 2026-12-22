from syncart import *
import csv


def readcsv(i):
    (p,) = (SRC.parent).glob("%02d_*.csv" % i)
    with p.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


valid = readcsv(21)
part = jload(SRC / "comparison_partition.json")
diag = jload(SRC / "comparison_diagnostics.json")
x = mm(diag["strain_percent"])
nms = ["DAMASK (CP)", "Direct CNN", "3D FNO", "Grain–voxel"]
cls = [ref, CNN, FNO, GV]
styles = ["-", "--", "-.", "-"]


def leg(f, top, cp=True):
    for j, pos in enumerate([0.47, 2.36, 3.962, 5.201] if cp else [-1, 1.34, 2.999, 4.435]):
        if j == 0 and not cp:
            continue
        legend_line(f, pos, top, nms[j], cls[j], style=styles[j], width=1.38, sz=7.89)


def modelpanel(a, q, interval=None, cp=True, cx=x):
    for j, u in enumerate([0, 2, 3, 1] if cp else [1, 2, 0]):
        i = j + int(not cp)
        if interval is not None:
            l, h = interval[:, u]
            a.fill_between(cx, l, h, color=cls[i], lw=0, alpha=0.105)
        a.plot(cx, q[u], ls=styles[i], lw=1.31 if i == 3 else 1.135, c=cls[i], zorder=4 + i)


def parts():
    f = page(7.57)
    colors = [macro, inter, intra]
    for j, (pos, tit) in enumerate(
        zip([0.964, 2.608, 4.614], ["Cell mean", "Intergranular", "Intragranular"])
    ):
        segment(f, pos, 0.161, pos + 0.19, 0.161, 4.6, colors[j])
        txt(f, pos + 0.27, 0.161, tit, 8.14)
    for l, p in enumerate([0.032, 3.621]):
        letter(f, p, 0.536, chr(97 + l))
        txt(
            f,
            p + 0.353,
            0.536,
            ["Full-field error", "Decrease relative to each baseline"][l],
            8.29,
            "bold",
        )
    a = box(f, 0.629, 0.83, 2.696, 1.844)
    b = box(f, 4.144, 0.83, 2.819, 1.844)
    unbox(a, "y")
    unbox(b, "y")
    refline(b)
    a.set(ylabel="MSE (MPa²)", ylim=(0, 10.1), yticks=np.arange(0, 11, 2), xlim=(-0.535, 2.535))
    b.set(
        ylabel="Baseline − G–V (MPa²)",
        ylim=(-1.16, 2.064),
        yticks=[-1, -0.5, 0, 0.5, 1, 1.5, 2],
        xlim=(-0.5, 2.5),
    )
    for ax in [a, b]:
        ax.tick_params(labelsize=7.0, pad=2.6, length=2.4)
        ax.set_xticks([])
    vals = diag["time"]
    for l, k in enumerate(G[2:]):
        item = vals[k]
        for i, j in enumerate([1, 2, 0]):
            bot = 0
            p = l + (i - 1) * 0.261
            for v, c in zip(item["mean"][j], colors):
                a.bar(
                    p,
                    v,
                    bottom=bot,
                    width=0.217,
                    color=c,
                    linewidth=0.38,
                    edgecolor="white",
                    zorder=3,
                )
                bot += v
            a.text(
                p,
                -0.057,
                lab[j],
                transform=a.get_xaxis_transform(),
                ha="right",
                va="top",
                rotation=54,
                rotation_mode="anchor",
                color=mc[j],
                fontsize=6.74,
            )
        for j in range(2):
            p = l + (-0.219 if j == 0 else 0.219)
            for i in range(3):
                lo, hi = mm(item["ci"])[:, j, i]
                y = item["diff"][j][i]
                b.errorbar(
                    p + (i - 1) * 0.113,
                    y,
                    yerr=[[y - lo], [hi - y]],
                    fmt=["o", "^"][j],
                    mec=colors[i],
                    ms=3.05,
                    mfc=colors[i],
                    mew=0.67,
                    capsize=1.8,
                    lw=0.82,
                    color=colors[i],
                    zorder=4,
                )
            b.text(
                p,
                -0.048,
                ["CNN", "FNO"][j],
                transform=b.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=6.76,
                color=mc[j + 1],
            )
            b.text(
                p,
                -0.153,
                short(item["gain"][j], 1) + "%",
                transform=b.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=6.76,
            )
        for ax in [a, b]:
            if l < 2:
                ax.axvline(l + 0.5, color=faint, lw=0.65)
            ax.text(
                l,
                -0.273,
                k,
                weight="bold",
                ha="center",
                va="center",
                transform=ax.get_xaxis_transform(),
                color=colorGroup[l + 2],
                fontsize=7.62,
            )
    segment(f, 0.034, 3.408, 7.048, 3.408, 0.53, "#b9c3ca")
    for k, g in enumerate(G[2:]):
        x0 = 0.733 + 2.202 * k
        letter(f, x0 - 0.674, 3.626, chr(99 + k))
        txt(f, x0 + 0.84, 3.626, g, 8.64, "bold", ha="center", col=colorGroup[2 + k])
        for u in range(2):
            l = box(f, x0, 3.892 + 1.749 * u, 1.799, 1.408)
            unbox(l, "y")
            refline(l)
            d0 = vals[g]
            ci = mm(d0["bands"])[u]
            for m, c in enumerate(colors):
                l.fill_between(x, *ci[:, m], color=c, alpha=0.115, lw=0)
                l.plot(x, d0["curve"][u][m], c=c, lw=1.23, ls=["--", "-", "-."][m])
            l.set(
                xlim=(0, 1),
                xticks=[0, 0.25, 0.5, 0.75, 1],
                xticklabels=["0", ".25", ".5", ".75", "1"],
                ylim=[(-0.21, 2.01), (-0.44, 5.31), (-2.9, 3.48)][k],
            )
            l.set_yticks([[0, 0.5, 1.0, 1.5, 2], [0, 1, 2, 3, 4, 5], [-2, -1, 0, 1, 2, 3]][k])
            if k == 0:
                l.set_ylabel(
                    ["CNN − G–V (MPa²)", "FNO − G–V (MPa²)"][u], labelpad=2.1, fontsize=7.82
                )
            l.tick_params(labelsize=7.0, length=2.48, pad=2.1)
            if u:
                l.set_xlabel("Nominal strain (%)", labelpad=1.9)
            else:
                l.tick_params(labelbottom=False)
    save(f, "FigS05_Error_partition")


def fidelity():
    f = page(6.399)
    for j, (xx, yy, tt) in enumerate(
        [
            (0.042, 0.139, "Amplitude and spatial correlation"),
            (3.635, 0.139, "Effect of amplitude rescaling"),
            (0.042, 3.333, "Spatial correlation during loading"),
            (3.635, 3.333, "Overlap of high-stress sites"),
        ]
    ):
        letter(f, xx, yy, chr(97 + j))
        txt(f, xx + 0.341, yy, tt, 8.47, "bold")
    a = box(f, 0.658, 0.798, 2.672, 1.901)
    b = box(f, 4.426, 0.798, 2.515, 1.759)
    d = box(f, 4.436, 3.858, 2.555, 2.061)
    gridXY = np.linspace(0.559, 0.921, 105)
    Y = np.linspace(0.07, 0.842, 115)
    u, v = np.meshgrid(gridXY, Y)
    cs = a.contour(
        u,
        v,
        1 + u * u - 2 * u * v,
        levels=[0.5, 0.7, 0.9, 1.1, 1.3, 1.5],
        linewidths=0.65,
        colors="#b9c2c4",
        zorder=0,
    )
    a.clabel(
        cs,
        fontsize=6.58,
        colors="#566270",
        fmt="%g",
        manual=[
            (0.58, 0.725),
            (0.58, 0.55),
            (0.875, 0.492),
            (0.584, 0.20),
            (0.799, 0.212),
            (0.89, 0.147),
        ],
        inline_spacing=3,
    )
    unbox(a)
    a.set(
        xlabel="RMS amplitude ratio, $A$",
        ylabel=r"Correlation, $\rho$",
        xlim=(0.56, 0.92),
        ylim=(0.07, 0.855),
        xticks=[0.6, 0.7, 0.8, 0.9],
        yticks=[0.2, 0.4, 0.6, 0.8],
    )
    for i, p in enumerate([0.643, 1.566, 2.47]):
        txt(f, p, 0.467, lab[[1, 2, 0][i]], 7.61, "bold", col=mc[[1, 2, 0][i]])
        a.plot(
            [p - 0.112],
            [f.ht - 0.467],
            marker=marks[[1, 2, 0][i]],
            markersize=4.12,
            color=mc[[1, 2, 0][i]],
            clip_on=False,
            transform=mpl.transforms.Affine2D().scale(1 / f.wd, 1 / f.ht) + f.transFigure,
        )
    for j, p in enumerate([4.361, 5.676]):
        xx = 0.01
        segment(
            f,
            p,
            0.467,
            p + 0.173,
            0.467,
            1.06,
            ink,
            marker="o",
            markersize=3.6,
            mfc=["white", ink][j],
            markevery=[0],
        )
        txt(f, p + 0.241, 0.467, ["Original", "Rescaled"][j], 7.48)
    unbox(b, "x")
    unbox(d, "x")
    b.axvline(0, color="#7f929b", ls="--", lw=0.67)
    b.set(xlim=(-12.5, 68), xticks=[0, 20, 40, 60], xlabel="Decrease in MSE (%)")
    d.set(xlim=(4, 60), xticks=[10, 20, 30, 40, 50, 60], xlabel="Top 5% overlap (%)")
    for z in [b, d]:
        z.set(yticks=np.arange(5), yticklabels=T, ylim=(4.5, -0.5))
        z.tick_params(axis="y", length=0, pad=4, labelsize=7.48)
    for i, name in enumerate(G):
        t = diag["space"][name]
        xy = mm(t["summary"])[[1, 2, 0], 1:3]
        a.plot(*xy.T, c=colorGroup[i], alpha=0.72, lw=0.76, zorder=1)
        for j in [1, 2, 0]:
            t1 = mm(t["summary"])[j]
            a.plot(
                *t1[1:3],
                ms=(8.15 if j == 2 else 4.27) if i == 4 else 4.94,
                mew=1.13 if i == 4 and j == 2 else 0.57,
                mfc="none" if i == 4 and j == 2 else mc[j],
                mec=mc[j] if i == 4 and j == 2 else "white",
                marker=marks[j],
                zorder=5,
            )
            y = i + {0: 0.227, 1: -0.227, 2: 0}[j]
            lo, hi = mm(t["tail_ci"])[:, j, 0] * 100
            d.plot([lo, hi], [y, y], color=mc[j], lw=1.06)
            d.plot(
                t["tail"][j][0] * 100, y, c=mc[j], marker=marks[j], mec="white", mew=0.35, ms=4.73
            )
        pos = [(0.725, 0.758), (0.75, 0.548), (0.709, 0.11), (0.593, 0.296), (0.858, 0.78)][i]
        anchor = [(0.679, 0.709), (0.717, 0.597), (0.682, 0.159), (0.612, 0.467), (0.85, 0.743)][i]
        a.annotate(
            T[i],
            xy=anchor,
            xytext=pos,
            fontsize=7.02,
            ha="left",
            va="center",
            color=colorGroup[i],
            weight="bold",
            bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="none", alpha=0.88),
            arrowprops=dict(arrowstyle="-", color=colorGroup[i], lw=0.52, shrinkB=3.0, shrinkA=1.3),
        )
        for j in [0, 1]:
            v = mm(t["gain"])[j, [0, 3]]
            e = mm(t["interval"])[:, j, [0, 3]]
            ys = i + np.array([-0.288, -0.116]) + j * 0.41
            for k in range(2):
                b.plot(e[:, k], np.repeat(ys[k], 2), c=mc[j + 1], lw=0.81)
                b.plot(
                    v[k],
                    ys[k],
                    c=mc[j + 1],
                    marker="o",
                    ms=3.81,
                    mew=0.82,
                    mfc=[mc[j + 1], "white"][1 - k],
                )
        y0 = 3.683 + i * 0.483
        z = box(f, 0.676, y0, 2.65, 0.402)
        unbox(z)
        z.axhline(0, color="#bac5cd", ls=":", lw=0.54)
        modelpanel(z, mm(t["time"]), cp=False, cx=x[1:])
        z.set(
            ylim=(-0.27, 0.89),
            xlim=(0, 1),
            yticks=[0, 0.8],
            yticklabels=["0", "0.8"],
            xticks=[0, 0.25, 0.5, 0.75, 1],
            xticklabels=["0", "0.25", "0.5", "0.75", "1"],
        )
        z.tick_params(labelsize=6.53, pad=1.7, length=1.8)
        if i == 4:
            z.set_xlabel("Nominal strain (%)", labelpad=1.25)
        else:
            z.tick_params(labelbottom=False)
        txt(f, 0.025, y0 + 0.202, T[i], 7.03, "bold", col=colorGroup[i])
    txt(f, 4.427, 3.594, "CNN", 7.55, "bold", col=CNN)
    txt(f, 5.172, 3.594, "FNO", 7.55, "bold", col=FNO)
    txt(f, 5.917, 3.594, "G–V", 7.55, "bold", col=GV)
    txt(f, 4.476, 3.099, "relative to CNN", 7.07, col=CNN)
    txt(f, 5.832, 3.099, "relative to FNO", 7.07, col=FNO)
    save(f, "FigS09_Spatial_fidelity")


def histories():
    f = page(7.36)
    leg(f, 0.14)
    for i, tag in enumerate(["Tensile stress", "Macroscopic bias", "Fluctuation error"]):
        xx = 0.026 + 2.367 * i
        letter(f, xx, 0.489, chr(97 + i))
        txt(f, xx + 0.356, 0.489, tag, 8.34, "bold")
    for j, name in enumerate(G):
        u = diag["strain_curves"][name]
        for i in range(3):
            y0 = 0.8 + j * 1.272
            l0 = 0.71 + 2.272 * i
            a = box(f, l0, y0, 1.741, 0.997)
            unbox(a, "y")
            if i == 0:
                modelpanel(a, np.array([u["ref"]] + u["mean"]))
                a.set(ylim=(0, 120), yticks=[0, 50, 100])
                txt(
                    f,
                    0.097,
                    y0 + 0.52,
                    T[j],
                    7.62,
                    "bold",
                    ha="center",
                    rotation=90,
                    col=colorGroup[j],
                )
            elif i == 1:
                refline(a)
                modelpanel(a, mm(u["bias"]), mm(u["ci"]), cp=False)
                a.set(
                    ylim=[(-7, 6), (-3.5, 2), (-4.5, 2), (-6, 1.8), (-2.6, 2.2)][j],
                    yticks=[
                        [-5, 0, 5],
                        [-3, -2, -1, 0, 1],
                        [-4, -2, 0, 2],
                        [-6, -4, -2, 0],
                        [-2, -1, 0, 1, 2],
                    ][j],
                )
            else:
                modelpanel(a, mm(u["within"]), cp=False)
                a.set(
                    ylim=(0, [9.4, 6.72, 2.1, 4.4, 4.64][j]),
                    yticks=[[0, 3, 6, 9], [0, 2, 4, 6], [0, 1, 2], [0, 2, 4], [0, 2, 4]][j],
                )
            a.set(
                xlim=(0, 1),
                xticks=[0, 0.25, 0.5, 0.75, 1],
                xticklabels=["0", "0.25", "0.5", "0.75", "1"],
            )
            a.tick_params(labelsize=7.08, pad=2.27, length=2.07)
            if j == 4:
                a.set_xlabel("Nominal strain (%)", labelpad=1.42)
            else:
                a.tick_params(labelbottom=False)
    for i, tit in enumerate(
        [r"$\bar{P}_{11}$ (MPa)", r"$\Delta\bar{P}_{11}$ (MPa)", r"RMSE of $W_{11}$ (MPa)"]
    ):
        txt(f, 1.59 + 2.272 * i, 0.654, tit, 7.42, ha="center", col=muted)
    save(f, "FigS12_Load_histories")


def fits():
    f = page(6.137)
    for i, ti in enumerate(
        [
            "Validation error",
            "Full-field test error",
            "Contributions at each scale",
            "C110 intergranular stress",
        ]
    ):
        x0 = 0.015 + (i % 2) * 3.531
        y = 0.135 + (i // 2) * 3.057
        letter(f, x0, y, chr(97 + i))
        txt(f, x0 + 0.362, y, ti, 8.49, "bold")

    def hdr(i, tag):
        xx = 0.633 + i * 1.09
        txt(f, xx, 0.45, tag, 7.58, "bold", col=[CNN, FNO, GV][i])
        p = 3.966 + i * 0.991
        segment(
            f,
            p,
            0.444,
            p + 0.11,
            0.444,
            0.6,
            ink,
            marker=["o", "^", "s"][i],
            markevery=[0],
            mfc="white",
            markersize=4.0,
        )
        txt(f, p + 0.125, 0.45, str(20261 + i), 7.18)

    for i, ti in enumerate(["CNN", "FNO", "G–V"]):
        hdr(i, ti)
    a = box(f, 0.64, 0.744, 2.65, 1.88)
    b = box(f, 4.165, 0.744, 2.747, 1.88)
    unbox(a, "y")
    unbox(b, "y")
    a.set(
        ylim=(9.44, 33),
        xticks=[0, 1, 2],
        xticklabels=[18, 36, 54],
        xlim=(-0.432, 2.429),
        ylabel="Validation MSE (MPa²)",
        xlabel="Field updates (thousands)",
    )
    b.set(
        ylim=(0, 16.4),
        yticks=[0, 4, 8, 12, 16],
        xticks=np.arange(3),
        xticklabels=T[2:],
        xlim=(-0.52, 2.52),
        ylabel="Test MSE (MPa²)",
    )
    b.tick_params(axis="x", pad=5)
    for h in range(3):
        vals = []
        for m in NAMES:
            ys = [
                float(v["score_full_MPa2"])
                for v in valid
                if v["model"] == m and int(v["seed"]) == 20261 + h and int(v["step"]) != 0
            ]
            vals.append(ys)
        for i, m in enumerate([1, 2, 0]):
            xp = np.arange(3) + (i - 1) * 0.194 + (h - 1) * 0.036
            a.plot(
                xp,
                vals[m],
                marker=["o", "^", "s"][h],
                mec=mc[m],
                mfc="white",
                c=mc[m],
                ms=3.80,
                lw=0.84,
                alpha=0.95,
                mew=0.88,
            )
        for i, tag in enumerate(G[2:]):
            y = mm(part["repeats"][tag]["errors"])[h, [1, 2, 0], 0]
            p = i + np.array([-0.258, 0, 0.258]) + (h - 1) * 0.044
            b.plot(p, y, c="#819097", lw=0.67, alpha=0.82)
            for j, m in enumerate([1, 2, 0]):
                b.plot(p[j], y[j], marker=["o", "^", "s"][h], ms=4.25, c=mc[m], mec=mc[m], mew=0.66)
    for i, (p, c, tit) in enumerate(
        zip([0.473, 1.336, 2.309], [macro, inter, intra], ["Cell", "Between", "Within"])
    ):
        segment(f, p, 3.527, p + 0.147, 3.527, 4.35, c)
        txt(f, p + 0.214, 3.527, tit, 7.22)
    c = box(f, 0.64, 3.808, 2.65, 1.780)
    d = box(f, 4.165, 3.808, 2.747, 1.78)
    for a0 in [c, d]:
        unbox(a0, "y")
        refline(a0)
        a0.set(xlim=(-0.5, 2.5))
        for l in [0.5, 1.5]:
            a0.axvline(l, color=faint, lw=0.6)
    c.set(ylim=(-1.36, 9), yticks=[-1, 0, 2, 4, 6, 8], ylabel="Baseline − G–V (MPa²)", xticks=[])
    for l, tag in enumerate(G[2:]):
        delta = mm(part["repeats"][tag]["delta"])
        for i in range(2):
            p = l + (i - 0.5) * 0.458
            for j in range(3):
                x0 = p + (j - 1) * 0.127
                plus = minus = 0
                for z, col in enumerate([macro, inter, intra]):
                    item = delta[j, i, z + 2]
                    c.bar(
                        x0,
                        item,
                        width=0.105,
                        bottom=plus if item >= 0 else minus,
                        color=col,
                        ec="white",
                        lw=0.16,
                        zorder=3,
                    )
                    if item >= 0:
                        plus += item
                    else:
                        minus += item
                c.plot(
                    x0,
                    plus + 0.335,
                    marker=["o", "^", "s"][j],
                    ms=2.8,
                    c=ink,
                    markerfacecolor="white",
                    mew=0.57,
                )
            c.text(
                p,
                -0.061,
                ["CNN", "FNO"][i],
                fontsize=6.5,
                ha="center",
                va="top",
                color=[CNN, FNO][i],
                transform=c.get_xaxis_transform(),
            )
        c.text(
            l,
            -0.187,
            tag,
            fontsize=7.54,
            weight="bold",
            ha="center",
            va="center",
            color=colorGroup[2 + l],
            transform=c.get_xaxis_transform(),
        )
    d.set(
        ylim=(-26, 67),
        yticks=[-20, 0, 20, 40, 60],
        ylabel="Decrease in MSE (%)",
        xticks=range(3),
        xticklabels=[r"$B_{11}$", r"$B_\perp$", r"$B_{22}$"],
    )
    d.tick_params(axis="x", labelsize=8.54, pad=4.05)
    for l, m in enumerate([7, 6, 5]):
        for i, col in enumerate([CNN, FNO]):
            p = l + (i - 0.5) * 0.447
            y = mm(part["repeats"]["C110"]["gains"])[:, i, m]
            for j in range(3):
                d.plot(
                    p + (j - 1) * 0.122,
                    y[j],
                    marker=["o", "^", "s"][j],
                    mfc="white",
                    ms=4.02,
                    mec=col,
                    mew=0.99,
                    zorder=4,
                )
            d.hlines(part["repeats"]["C110"]["gain"][i][m], p - 0.188, p + 0.188, lw=1.2, color=col)
    txt(f, 4.124, 3.527, "vs CNN", 7.43, "bold", col=CNN)
    txt(f, 4.985, 3.527, "vs FNO", 7.43, "bold", col=FNO)
    segment(f, 5.92, 3.527, 6.09, 3.527, 1.31, ink)
    txt(f, 6.175, 3.527, "Pooled", 7.32)
    save(f, "FigS15_Replicate_fits")


NAMES = part["model"]


def run():
    parts()
    fidelity()
    histories()
    fits()
