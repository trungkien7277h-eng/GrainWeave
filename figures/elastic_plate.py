"""Orientation-dependent Young modulus, slip scale and grain stresses."""
from art import *
from matplotlib.tri import Triangulation


def axes(n=190):
    pts = []
    tris = []
    for i in range(n + 1):
        ix = len(pts)
        for j in range(i + 1):
            pts.append([i / n, j / n, 1])
            if i >= 1 and j < i:
                tris.append([ix - i + j, ix + j, ix + j + 1])
                if j < i - 1:
                    tris.append([ix - i + j, ix + j + 1, ix - i + j + 1])
    pts = mm(pts)
    pts /= np.linalg.norm(pts, axis=-1)[:, None]
    xy = pts[:, :2] / (1 + pts[:, 2:])
    return pts, Triangulation(*xy.T, triangles=np.array(tris))


def fields(x):
    v = []
    w = []
    for e in [-1, 1]:
        for f in [-1, 1]:
            n = np.array([1, e, f])
            for omit in range(3):
                a = np.cross(n, np.eye(3)[omit])
                v.append(a / np.sqrt(2))
                w.append(n / np.sqrt(3))
    m = np.abs((x @ np.array(v).T) * (x @ np.array(w).T))
    c11, c12, c44 = 106.75, 60.41, 28.34
    s11 = (c11 + c12) / ((c11 - c12) * (c11 + 2 * c12))
    E = 1 / (s11 - (1 / (c11 - c12) - 0.5 / c44) * (1 - (x**4).sum(axis=1)))
    S = 31 * (2 / (m**21).sum(-1)) ** 0.05
    return E, S


def diagram():
    a, b = axes()
    EE, SS = fields(a)
    gg = jload(SRC / "elastic_link.json")["groups"]
    f = page(5.37)
    Ecol, Scol = "#006d78", "#9a3f29"
    cm0 = LinearSegmentedColormap.from_list(
        "Elas", ["#f8f5d3", "#c8e5c2", "#6cc4b4", "#278a91", "#235573", "#142c4d"]
    )
    cm1 = LinearSegmentedColormap.from_list(
        "Slip", ["#fcf8e9", "#f6d69c", "#e68a4e", "#b64438", "#6d2247", "#361538"]
    )
    for j, (val, ttl, unit, cm, ticks) in enumerate(
        [
            (EE, "Directional stiffness", r"$E_g$ (GPa)", cm0, [63, 66, 69, 72, 75]),
            (SS, "Axial slip stress scale", r"$S_g$ (MPa)", cm1, [60, 70, 80, 90, 100, 110]),
        ]
    ):
        x = j * 3.55
        letter(f, x + 0.04, 0.13, "ab"[j])
        txt(f, x + 0.4, 0.13, ttl, 9.35, "bold")
        ax = box(f, x + 0.06, 0.28, 2.47, 2.35)
        ax.set_aspect("equal")
        ax.set(xlim=(-0.052, 0.467), ylim=(-0.066, 0.427))
        cs = ax.tricontourf(
            b, val, levels=np.linspace(*[(63, 76), (60, 116)][j], 65), cmap=cm, antialiased=False
        )
        cs.set_edgecolor("face")
        cs.set_linewidth(0.1)
        ax.tricontour(b, val, levels=ticks[1:], colors="white", linewidths=0.44, alpha=0.75)
        edge = np.sqrt(2 - np.linspace(0, 0.3660254, 110) ** 2) - 1
        y = np.linspace(0, 0.3660254, 110)
        ax.plot([0, *edge, 0], [0, *y, 0], color=ink, lw=0.65)
        for X, Y, t in [(0, -0.033, "100"), (0.4142, -0.033, "110"), (0.367, 0.399, "111")]:
            ax.text(X, Y, t, ha="center", va="center", size=8.65, weight="bold")
        ax.axis("off")
        bar = box(f, x + 2.71, 0.67, 0.127, 1.62)
        cb = f.colorbar(cs, cax=bar, ticks=ticks)
        cb.outline.set_linewidth(0.45)
        txt(f, x + 2.834, 0.48, unit, 8.7, "normal", ha="center")
    segment(f, 0.04, 2.64, 7.04, 2.64, lw=0.48)
    legend_line(f, 0.86, 2.856, r"Grain stress with $E_g$", Ecol, "-", 0.31, 1.6, 8.7)
    legend_line(f, 3.89, 2.856, r"Grain stress with $S_g$", Scol, "--", 0.31, 1.6, 8.7)
    for i, g in enumerate(G[2:]):
        x = 0.51 + 2.26 * i
        q = gg[g]
        r = q["rho"][0][1]
        ix = mm(q["indices"]) / 640
        letter(f, x - 0.09, 3.15, "cde"[i], 9)
        txt(f, x + 0.21, 3.15, g, 9, "bold", col=colorGroup[i + 2])
        txt(f, x + 1.89, 3.15, r"$r(E_g,S_g)=" + f"{r:+.2f}" + r"$", 8.45, ha="right")
        ax = box(f, x, 3.39, 1.90, 1.52)
        unbox(ax)
        refline(ax)
        ax.set_xlim(0, 1)
        ax.set_ylim(-1, 1)
        ax.set_xticks([0, 0.25, 0.50, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        if i == 0:
            ax.set_ylabel("Correlation", labelpad=3)
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Nominal strain (%)", labelpad=3.3)
        for k, (c, ls) in enumerate([(Ecol, "-"), (Scol, "--")]):
            ci = mm(q["curve_ci"][k])
            assert ci.shape == (64, 2)
            ax.fill_between(ix, *ci.T, color=c, lw=0, alpha=0.15)
            ax.plot(ix, q["curves"][k], color=c, lw=1.45, ls=ls)
    save(f, "Fig07_Orientation_and_slip")


if __name__ == "__main__":
    diagram()
