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


def validation():
    f = page(5.93)
    legend_line(f, 1.033, 0.126, "Direct CNN", CNN, width=1.45, marker="o", style="--")
    legend_line(f, 2.75, 0.126, "3D FNO (a)", FNO, width=1.36, marker="^", style="-.")
    legend_line(f, 4.51, 0.126, "Grain–voxel", GV, width=1.42, marker="s")
    q = jload(SRC / "coverage.json")["plans"]
    q["800"]["scratch/FNO"] = dict(
        validation_scores=np.array(
            [
                [float(a["score_full_MPa2"]), float(a["step"])]
                for a in valid
                if a["model"] == "FNO" and int(a["seed"]) == 20261
            ]
        ),
        selected_step=min(
            (
                int(a["step"])
                for a in valid
                if a["model"] == "FNO" and int(a["seed"]) == 20261 and int(a["selected"]) == 1
            )
        ),
    )
    for k, c in enumerate(["800", "928"]):
        for h, route in enumerate(["scratch", "ft"]):
            x = 0.683 + k * 3.552
            y = 0.499 + h * 2.727
            a = box(f, x, y + 0.268, 2.665, 1.827)
            letter(f, x - 0.628, y, chr(97 + 2 * h + k))
            txt(
                f,
                x - 0.29,
                y,
                ["800", "928"][k] + [" trajectories, from scratch", " trajectories, fine-tuned"][h],
                8.7,
                "bold",
            )
            unbox(a, "y")
            if h == 0:
                a.set_yscale("log")
                a.set(ylim=(7.8, 1120))
                a.set_yticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1000"])
                a.set_xticks([0, 18, 36, 54])
                a.set_xlim(-2.5, 57)
                b = a.inset_axes([0.394, 0.404, 0.58, 0.51])
                unbox(b)
                b.set(
                    xlim=(14, 58), ylim=(9.85, 16.3), yticks=[10, 12, 14, 16], xticks=[18, 36, 54]
                )
                b.tick_params(labelsize=6.6, pad=1.35, length=2.3, width=0.55)
                b.patch.set_alpha(1)
            else:
                a.set(ylim=(11.53, 15.53))
                a.set_yticks([12, 13, 14, 15])
                a.set_xlim(-0.25, 6.35)
                a.set_xticks([0, 2, 4, 6])
            if k == 0:
                a.set_ylabel("Validation MSE (MPa²)")
            a.set_xlabel("Field updates (thousands)")
            for i, m in enumerate(["CNN", "H", "FNO"] if h == 0 and k == 0 else ["CNN", "H"]):
                u = q[c][route + "/" + m]
                scores = mm(u["validation_scores"])
                assert int(scores[np.argmin(scores[:, 0]), 1]) == u["selected_step"]
                kwargs = dict(
                    c=[CNN, GV, FNO][i],
                    marker=["o", "s", "^"][i],
                    ms=4.55,
                    mew=0.89,
                    mfc=["white", GV, "white"][i],
                    ls=["--", "-", "-."][i],
                    lw=1.23,
                )
                a.plot(scores[:, 1] / 1000, scores[:, 0], **kwargs)
                if h == 0:
                    kwargs.update(ms=3.05, lw=1.0)
                    b.plot(scores[1:, 1] / 1000, scores[1:, 0], **kwargs)
    save(f, "FigS02_Checkpoints")


def parity():
    d = jload(SRC / "comparison_densities.json")
    a = part["full"]["all"]
    arr = mm(d["hist"])
    norm = LogNorm(1.0e-7, 1.0e-2)
    f = page(5.545)
    pids = [2, 1, 0, 3]
    sc = [2, 1, 0, 4]
    titles = ["Cell mean", "Grain average", "Full field", "Within-grain fluctuation"]
    for i, title in enumerate(titles):
        txt(f, 1.295 + 1.643 * i, 0.157, title, 8.06, "bold", ha="center")
    for j, m in enumerate((1, 2, 0)):
        y = 0.386 + j * 1.478
        txt(f, 0.097, y + 0.562, lab[m], 8.75, "bold", ha="center", rotation=90, col=mc[m])
        for i, k in enumerate(pids):
            x0 = 0.708 + 1.642 * i
            a0 = box(f, x0, y, 1.17, 1.17)
            lo, hi = d["limits"][k]
            img = arr[k, m].T
            im = a0.imshow(
                np.ma.masked_less_equal(img, 0),
                norm=norm,
                cmap=heat,
                origin="lower",
                interpolation="nearest",
                extent=(lo, hi, lo, hi),
                rasterized=True,
            )
            a0.plot([lo, hi], [lo, hi], lw=0.69, c="#33475d", ls=(0, (3, 2)))
            tick = [-40, 0, 40] if k == 3 else [0, 75, 150]
            a0.set(xticks=tick, yticks=tick, xlim=(lo, hi), ylim=(lo, hi))
            a0.tick_params(labelsize=6.95, pad=1.74, length=2.4)
            r2 = a["ax_r2"][m][sc[i]]
            err = a["ax"][m][sc[i]]
            opts = dict(
                transform=a0.transAxes,
                fontsize=7.02,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.63, alpha=0.88),
            )
            a0.text(0.044, 0.95, "$R^2$ = %.3f" % r2, ha="left", va="top", **opts)
            a0.text(0.956, 0.063, "%.2f MPa" % err, va="bottom", ha="right", **opts)
    txt(f, 3.691, 4.797, "Simulated axial stress (MPa)", 8.25, ha="center")
    txt(f, 0.26, 2.411, "Predicted axial stress (MPa)", 7.85, ha="center", rotation=90)
    ca = box(f, 2.291, 5.065, 4.095, 0.095)
    cb = f.colorbar(
        im, cax=ca, orientation="horizontal", ticks=np.logspace(-7, -2, 6), extend="max"
    )
    cb.ax.tick_params(which="major", pad=1.2, length=2.22, labelsize=7.10)
    cb.ax.minorticks_off()
    cb.outline.set_linewidth(0.45)
    txt(f, 0.461, 5.106, "Weight per bin", 8.12)
    save(f, "FigS03_Axial_stress")


def ordering():
    f = page(5.436)
    leg(f, 0.157)
    for j, g in enumerate(G[2:]):
        q = diag["slip"][g]
        for i, lab0 in enumerate(["rho", "effect"]):
            l = 0.63 + 2.236 * j
            y = 0.658 + 2.39 * i
            a = box(f, l, y, 1.864, 1.68)
            letter(f, l - 0.55, y - 0.235, chr(97 + 3 * i + j))
            txt(f, l + 0.871, y - 0.238, g, 8.73, "bold", col=colorGroup[j + 2], ha="center")
            unbox(a, "y")
            refline(a)
            modelpanel(a, mm(q[lab0]), mm(q[lab0 + "_ci"]), True, x[1:])
            a.set(
                xticks=[0, 0.25, 0.5, 0.75, 1],
                xticklabels=["0", "0.25", "0.5", "0.75", "1"],
                xlim=(0, 1),
            )
            if i == 0:
                a.set(ylim=(-0.78, 1.03), yticks=[-0.5, 0, 0.5, 1])
                if j == 0:
                    a.set_ylabel(r"Correlation of $S_g$ and $B_{11,g}$", labelpad=2.1)
            else:
                a.set_xlabel("Nominal strain (%)", labelpad=2.3)
                a.set_ylim([-0.88, -0.7, -0.8][j], [3.38, 6.65, 9.9][j])
                a.set_yticks([np.arange(0, 4), np.arange(0, 7, 2), np.arange(0, 10, 3)][j])
                if j == 0:
                    a.set_ylabel("Grain stress gap (MPa)")
            a.tick_params(labelsize=7.0, pad=2.4, length=2.5)
    save(f, "FigS04_Grain_ordering")


def tensor():
    f = page(7.43)
    for i, k in enumerate([0, 2, 3, 4]):
        y = 0.128 + i * 1.817
        letter(f, 0.028, y, chr(97 + i), 9.4)
        txt(
            f,
            0.385,
            y,
            ["Full field", "Cell mean", "Intergranular stress", "Intragranular fluctuation"][i],
            8.55,
            "bold",
        )
        if i == 0:
            txt(f, 7.01, y, "Baseline − G–V   (MPa²)", 8.07, ha="right")
        vals = np.array([part["components"][g]["x"] for g in G[2:]])[:, :, k, :]
        matrix(f, y + 0.345, vals, ht=0.212, sz=7.28, scale=max(abs(vals).max(), 0.3))
    save(f, "FigS08_Tensor_contributions")


def run():
    validation()
    parity()
    ordering()
    tensor()
