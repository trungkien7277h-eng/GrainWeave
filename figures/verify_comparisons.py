"""Independent arithmetic checks for the grain and Fourier comparisons. No individual fields required."""
from pathlib import Path
import csv, math, statistics as st
from figure_paths import SOURCE as base


def data(k):
    (path,) = base.glob("%02d_*.csv" % k)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def idx(n, *names):
    rows = data(n)
    d = {tuple(x[k] for k in names): x for x in rows}
    assert len(d) == len(rows)
    return d


checked = 0


def v(a):
    return float(a)


def close(x, y, abs_tol=3e-8):
    global checked
    assert math.isfinite(v(x)) and math.isclose(v(x), v(y), rel_tol=2e-8, abs_tol=abs_tol), (x, y)
    checked += 1


g = idx(16, "group", "fit")
z = idx(18, "group", "fit", "model", "quantity")
h = idx(20, "group", "fit", "model")
c = idx(19, "group", "fit", "method", "baseline", "quantity")
a = idx(13, "group", "seed", "quantity")
fit = ["20261", "20262", "20263"]
model = ["GV", "CNN", "FNO"]
t0 = ["random", "weak", "C100", "C110", "C111"]
for (k, s), r in g.items():
    G = lambda m: v(r[m])
    e0 = G("CP_grain_only")
    close(e0 + G("GV_grain_error"), G("GV_grain_only"))
    close(G("GV_full"), G("GV_grain_error") + G("GV_intra"), 2e-5)
    close(100 * (1 - G("GV_full") / G("GV_grain_only")), G("gain_vs_predicted_broadcast_pct"))
    close(100 * (1 - G("GV_intra") / e0), G("saved_W_pct"))
    close(e0 - G("GV_full"), G("exact_broadcast_minus_GV"))
    assert 0 <= G("wins_vs_predicted") <= G("histories")
    for n, field in [("full", "GV_full"), ("W", "GV_intra"), ("grain", "GV_grain_error")]:
        close(z[k, s, "GV", n]["MSE_MPa2"], G(field), 2e-5 if n == "grain" else 3e-8)
    if s == "pooled":
        for col in ["CP_grain_only", "GV_grain_error", "GV_full", "GV_grain_only", "GV_intra"]:
            close(G(col), st.mean(v(g[k, f][col]) for f in fit))
for k in t0 + ["all", "strong", "paired_C100", "paired_C110", "paired_C111"]:
    rows = [r for r in data(17) if r["group"] == k]
    assert len(rows) == 65
    for j, r in enumerate(rows):
        close(r["progress"], v(r["solver_index"]) / 640)
        close(r["frame"], j)
        close(v(r["CP_grain_only"]) + v(r["GV_grain_error"]), r["GV_grain_only"])
        close(v(r["GV_intra"]) + v(r["GV_grain_error"]), r["GV_full"], 2e-5)
    for col in ["CP_grain_only", "GV_grain_error", "GV_full", "GV_grain_only", "GV_intra"]:
        close(g[k, "pooled"][col], st.mean(v(r[col]) for r in rows))
for (k, s, m, q), r in z.items():
    e = v(r["MSE_MPa2"])
    close(e, v(r["RMSE_MPa"]) ** 2)
    close(v(r["P11_RMSE_MPa"]) ** 2, r["P11_MSE_MPa2"])
    if s == "pooled":
        for field in [
            "MSE_MPa2",
            "MAE_MPa",
            "P11_MSE_MPa2",
            "P11_R2",
            "tensor_R2",
            "P22_MSE_MPa2",
            "P33_MSE_MPa2",
        ]:
            close(st.mean(v(z[k, f, m, q][field]) for f in fit), r[field])
    if m in model[:2] and (k, s, q) in a:
        close(e, a[k, s, q][m + "_MSE_MPa2"])
    if q == "W":
        u = h[k, s, m]
        mag = v(u["amplitude"])
        corr = v(u["rho"])
        assert -1 <= corr <= 1
        close(v(g[k, s]["CP_grain_only"]) * (1 + mag**2 - 2 * mag * corr), e)
        close(2 * mag * corr - mag**2, r["tensor_R2"])
        if s == "pooled":
            close(st.mean(v(h[k, f, m]["top5_overlap"]) for f in fit), u["top5_overlap"])
    if q in ["full", "grain"]:
        pair = ["grain", "W"] if q == "full" else ["macro", "B"]
        close(e, sum(v(z[k, s, m, u]["MSE_MPa2"]) for u in pair))
    if k in ["strong", "all", "paired_strong"]:
        if k == "all":
            sub = t0
        elif k == "strong":
            sub = t0[2:]
        else:
            sub = ["paired_" + w for w in t0[2:]]
        close(
            e,
            sum(v(z[w, s, m, q]["MSE_MPa2"]) * v(z[w, s, m, q]["trajectories"]) for w in sub)
            / v(r["trajectories"]),
        )
for (k, s, m, b, q), r in c.items():
    if q != "top5_overlap":
        a1 = v(z[k, s, m, q]["MSE_MPa2"])
        a2 = v(z[k, s, b, q]["MSE_MPa2"])
        close(a2 - a1, r["difference_favouring_method"])
        close(100 * (1 - a1 / a2), r["percent_reduction"])
        assert v(r["lower_pct"]) <= v(r["upper_pct"])
    else:
        close(
            v(h[k, s, m]["top5_overlap"]) - v(h[k, s, b]["top5_overlap"]),
            r["difference_favouring_method"],
        )
    assert v(r["lo"]) <= v(r["hi"])
    assert 0 <= int(r["trajectories_better"]) <= int(r["trajectories"])
for r in data(22):
    f, b, q = r["fit"], r["baseline"], r["quantity"]
    u, w = [c["paired_" + r[s], f, "GV", b, q] for s in ["first", "second"]]
    close(v(u["percent_reduction"]) - v(w["percent_reduction"]), r["paired_difference_pp"])
    close(
        v(u["difference_favouring_method"]) - v(w["difference_favouring_method"]), r["delta_MPa2"]
    )
    assert int(r["maps"]) == 36
x = data(21)
a0 = data(15)
assert len(x) == 36
for seed in fit:
    for m in model:
        part = [r for r in x if r["seed"] == seed and r["model"] == m]
        assert len(part) == 4 and [int(r["step"]) for r in part] == [0, 18000, 36000, 54000]
        assert [r for r in part if r["selected"] == "1"] == [
            min(part, key=lambda r: v(r["score_full_MPa2"]))
        ]
        if m != "FNO":
            for a1 in part:
                p = next(
                    r
                    for r in a0
                    if r["seed"] == seed and r["model"] == m and r["update"] == a1["step"]
                )
                close(p["equal_texture_MSE_MPa2"], a1["score_full_MPa2"])
print(
    "Verified aggregate grain reconstruction, three paired models and geometry contrasts:", checked
)
