"""Independent checks of aggregate conditioning and upper-tail results. Standard library only."""
from pathlib import Path
from math import isclose, fsum
from statistics import mean
import csv

from figure_paths import SOURCE as ROOT


def load(index):
    (name,) = ROOT.glob(f"{index:02}_*.csv")
    with name.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


counter = 0


def equal(got, target, tol=1e-8):
    global counter
    if not isclose(float(got), float(target), rel_tol=tol, abs_tol=tol):
        raise ValueError(f"{got} vs {target}")
    counter += 1


def index(rows, *cols):
    d = {tuple(r[c] for c in cols): r for r in rows}
    equal(len(d), len(rows))
    return d


def col(rows, key):
    return [float(row[key]) for row in rows]


def area(x, y):
    return fsum((b - a) * (u + v) * 0.5 for a, b, u, v in zip(x, x[1:], y, y[1:])) / (x[-1] - x[0])


seeds = ("20261", "20262", "20263")
eff, path, val, centred, parts, sites, pop = map(load, range(23, 30))
effects = index(eff, "group", "fit")
loc = index(sites, "group", "fit")
contrast = index(parts, "group", "fit", "window")
ref = index(load(18), "group", "fit", "model", "quantity")
spatial = index(load(20), "group", "fit", "model")
for seed in seeds:
    starts = []
    for m in ["grain", "cell"]:
        vv = [v for v in val if v["seed"] == seed and v["model"] == m]
        equal(len(vv), 4)
        starts.append(next(v["validation_MSE"] for v in vv if int(v["step"]) == 0))
        (selected,) = [v for v in vv if int(v["selected"])]
        best = min(vv, key=lambda v: (float(v["validation_MSE"]), int(v["step"])))
        equal(selected["step"], best["step"])

    equal(*starts)

for (group, seed), r in effects.items():
    f = lambda k: float(r[k])
    g, c = f("grain_W"), f("cell_W")
    equal(f("W_increase_pct"), 100 * (c / g - 1))
    equal(f("W_decrease_pct"), 100 * (1 - g / c))
    equal(f("W_excess_MPa2"), c - g)
    equal(f("overlap_difference_pp"), f("grain_overlap") - f("cell_overlap"))
    equal(f("grain_M"), f("cell_M"), 2e-6)
    for mod in ["grain", "cell"]:
        equal(f(mod + "_full"), f(mod + "_W") + f(mod + "_M"), 1e-6)
    for quantity, key in [("full", "grain_full"), ("W", "grain_W"), ("grain", "grain_M")]:
        row = ref.get((group, seed, "GV", quantity))
        if row is not None:
            equal(row["MSE_MPa2"], f(key), 1e-6)
    row = spatial.get((group, seed, "GV"))
    if row is not None:
        equal(row["amplitude"], f("grain_A"))
        equal(row["rho"], f("grain_rho"))
        equal(float(row["top5_overlap"]) * 100, f("grain_overlap"))
    if seed != "pooled":
        continue
    for key in ["grain_W", "cell_W", "grain_full", "cell_full", "grain_overlap", "cell_overlap"]:
        equal(f(key), mean(float(effects[group, k][key]) for k in seeds))
    pp = sorted((v for v in path if v["group"] == group), key=lambda v: int(v["frame"]))
    equal(len(pp), 65)
    x = col(pp, "extension_pct")
    equal(x[0], 0)
    equal(x[-1], 1)
    for v in pp:
        equal(v["difference"], float(v["cell"]) - float(v["grain"]))
    for key, mod in [("grain", "grain"), ("cell", "uniform")]:
        y = col(pp, key)
        equal(mean(y), f(key + "_W"))
        for kind, val0 in [("end", y[-1]), ("strain", area(x, y)), ("states", mean(y))]:
            item = contrast.get((group, seed, kind))
            if item:
                equal(val0, item[mod + "_error"])

for (group, seed, window), r in contrast.items():
    f = lambda k: float(r[k])
    for key in ("grain", "uniform"):
        a, rho = f(key + "_A"), f(key + "_rho")
        equal(f(key + "_error"), f("truth") * (1 + a * a - 2 * a * rho))
        equal(f(key + "_pattern"), f("truth") * (1 - rho * rho))
        equal(f(key + "_scale"), f("truth") * (a - rho) ** 2)
    for term in ["error", "pattern", "scale"]:
        equal(f("delta_" + term), f("uniform_" + term) - f("grain_" + term))
    equal(f("delta_error"), f("delta_pattern") + f("delta_scale"))
    equal(f("delta_error"), f("d11") + f("d22") + f("d33") + f("d_other"))
    if window == "states":
        z = effects[group, seed]
        equal(z["grain_W"], f("grain_error"))
        equal(z["cell_W"], f("uniform_error"))

for r in centred:
    equal(r["reduction"], 100 * (1 - float(r["mse_GV"]) / float(r["mse_ref"])))
for (group, fit), r in loc.items():
    for m in ("CNN", "FNO", "uniform", "GV_mean", "CP_mean"):
        equal(r["pp_vs_" + m], float(r["GV"]) - float(r[m]))
    assert float(r["cutoff_ties_CP"]) >= 0
    if fit == "pooled":
        for key in ("CNN", "FNO", "GV", "uniform", "GV_mean", "CP_mean"):
            equal(r[key], mean(float(loc[group, k][key]) for k in seeds))
for t in pop:
    p = loc[t["group"], "pooled"]
    equal(t["outside_count"], int(p["n"]) - int(p["max_grain_hits"]))
    equal(t["peak_not_in_first"], 100 * float(t["outside_count"]) / float(p["n"]))
    equal(t["outside_pct"], p["outside_highest_pct"])
    for k in ("CNN", "FNO", "GV", "uniform", "GV_mean", "CP_mean"):
        equal(t[k], p[k])

for r in effects.values():
    if r.get("n_W_better"):
        assert 0 <= int(r["n_W_better"]) <= int(r["n"])
print("Paired decoder checks passed:", counter)
print("Group      N     MSE with states    MSE with uniform input   Increase (%)")
for group in ("all", "random", "weak", "paired_C100", "C110", "C111"):
    z = effects[group, "pooled"]
    print(
        "%-12s %3s   %10.4f      %14.4f            %+6.2f"
        % (group, z["n"], float(z["grain_W"]), float(z["cell_W"]), float(z["W_increase_pct"]))
    )
