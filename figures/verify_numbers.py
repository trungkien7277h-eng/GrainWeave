"""Reconstruct manuscript comparisons from aggregate CSVs, using only Python 3.10+.
Run from the data directory with python scripts/verify_numbers.py.
This verifies arithmetic and units, without reading the individual test fields.
"""
from pathlib import Path
import csv
from math import fsum, isclose, isfinite, sqrt
from statistics import mean
from collections import defaultdict

from figure_paths import SOURCE as BASE


def data(i):
    (f,) = BASE.glob(f"{i:02d}_*.csv")
    with f.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def index(i, *cols):
    seq = data(i)
    table = {tuple(r[c] for c in cols): r for r in seq}
    if len(table) != len(seq):
        raise ValueError("Duplicate keys in table " + str(i))
    return table


passed = 0


def same(a, b, *tag):
    global passed
    a, b = float(a), float(b)
    if not (isfinite(a) and isfinite(b) and isclose(a, b, abs_tol=5e-8, rel_tol=2e-8)):
        raise ValueError(f"{tag} gives {a} vs {b}")
    passed += 1


a = index(1, "group", "model", "scale")
c = index(2, "group", "model", "scale")
e = index(3, "group", "scale")
m = index(4, "training", "texture", "evaluation", "scale")
f = index(5, "route", "train_count", "group", "model")
stats = index(7, "centre", "increment")
tails = index(8, "texture", "model")
base = index(9, "model", "texture", "seed")
counts = index(10, "dataset", "grains", "texture")
textures = ["random", "weak", "C100", "C110", "C111"]
field, grain, mu, bt, wt = "field", "grain_average", "cell_mean", "grain_contrast", "within_grain"
models = ("CNN", "GV")


def mse(g, j, l=field):
    return float(a[g, j, l]["tensor_MSE_MPa2"])


def delta(g, l):
    return mse(g, "CNN", l) - mse(g, "GV", l)


def pct(g, l=field):
    return 100 * delta(g, l) / mse(g, "CNN", l)


for D, N in [("main", 800), ("expanded", 928)]:
    for col, n in [("train", N), ("validation", 120), ("test", 168)]:
        same(sum(int(v[col]) for k, v in counts.items() if k[0] == D), n, D, col)
for i, j in [("10", 10), ("20", 20), ("30", 30)]:
    for g in textures:
        for key in ("validation", "test"):
            same(counts["main", i, g][key], counts["expanded", i, g][key], i, g, key)
for k, v in a.items():
    g, j, l = k
    for col in ("axial", "tensor"):
        same(float(v[col + "_RMSE_MPa"]) ** 2, v[col + "_MSE_MPa2"], k, col)
    same(
        mean(float(c[k][f"P{r}{s}_MSE_MPa2"]) for r in "123" for s in "123"),
        mse(*k),
        "9 entries",
        k,
    )
    same(c[k]["P11_MSE_MPa2"], v["axial_MSE_MPa2"], "P11", k)
    # Table 05 also reports a different, equal-geometry weighting.
    # Match only the populations and weights that occur in both files.
    cross = {
        "all": "all_case_weighted",
        "strong": "strong_case_weighted",
        "G10": "G10-all",
        "G20": "G20-all",
        "G30": "G30-all",
        "G10_C100_match": "G10-paired-C100",
    }
    z = cross.get(g, g.replace("_", "-"))
    if ("scratch", "800", z, j) in f:
        record = f["scratch", "800", z, j]
        same(record["trajectories"], v["trajectories"], "population", k)
        same(record["field_MSE_MPa2"], mse(g, j), "main fit", k)
    if l == field:
        same(mse(g, j), mse(g, j, wt) + mse(g, j, bt) + mse(g, j, mu), "Eq. 16", k)
        same(mse(g, j, grain), mse(g, j, mu) + mse(g, j, bt), "Grain level", k)

for (g, l), r in e.items():
    same(r["MSE_decrease_MPa2"], delta(g, l), "Absolute difference", g, l)
    same(r["reduction_percent"], pct(g, l), "Relative difference", g, l)
    if not 0 <= int(r["lower_GV_MSE_count"]) <= int(r["trajectories"]):
        raise ValueError("Invalid count")
for l in (field, grain, mu, bt, wt):
    for g, partition in [
        ("all", textures),
        ("strong", textures[2:]),
        ("paired", ["matched_" + k for k in textures[2:]]),
    ]:
        n = int(e[g, l]["trajectories"])
        same(sum(int(e[t, l]["trajectories"]) for t in partition), n, "Subset sizes", g)
        same(
            sum(int(e[t, l]["lower_GV_MSE_count"]) for t in partition),
            e[g, l]["lower_GV_MSE_count"],
            "Wins",
            g,
        )
        for j in models:
            same(
                fsum(mse(t, j, l) * int(e[t, l]["trajectories"]) for t in partition) / n,
                mse(g, j, l),
                "Pooled MSE",
                g,
                j,
                l,
            )
for (t, g, v, l), r in m.items():
    same(r["n"], 36, "Matched cells")
    x, y = (float(r[j + "_MSE_MPa2"]) for j in models)
    same(r["MSE_decrease_MPa2"], x - y, "Matched reduction", t, g, v)
    same(r["reduction_percent"], 100 * (1 - y / x), "Matched percent", t, g, v)
    if l == field:
        for j in models:
            col = j + "_MSE_MPa2"
            same(
                r[col],
                sum(float(m[t, g, v, h][col]) for h in (mu, bt, wt)),
                "Matched Eq. 16",
                t,
                g,
                v,
                j,
            )
    if v == "original" and t == "800_scratch":
        for j in models:
            same(r[j + "_MSE_MPa2"], mse("matched_" + g, j, l), "Main matched cross-check", g, j, l)
for k, r in f.items():
    same(
        r["field_MSE_MPa2"],
        float(r["grain_average_MSE_MPa2"]) + float(r["within_MSE_MPa2"]),
        "Other fits",
        k,
    )

history = defaultdict(list)
for row in data(6):
    history[row["texture"], row["model"]].append(row)
    same(row["extension_percent"], int(row["increment"]) / 640, "Strain coordinate")
    same(
        row["bias_MPa"],
        float(row["predicted_P11_MPa"]) - float(row["reference_P11_MPa"]),
        "Axial bias",
    )
grid = list(range(0, 129, 4)) + list(range(144, 641, 16))
for (g, j), path in history.items():
    if [int(r["increment"]) for r in path] != grid:
        raise ValueError((g, j, "Query grid"))
    for l in (field, grain, mu, bt, wt):
        same(
            mean(float(v[l + "_P11_RMSE_MPa"]) ** 2 for v in path),
            a[g, j, l]["axial_MSE_MPa2"],
            "Integral by query",
            g,
            j,
            l,
        )
for (g, j), t in tails.items():
    amp, rho = float(t["amplitude"]), float(t["correlation"])
    same(t["W_MSE_MPa2"], mse(g, j, wt), "Fluctuation", g, j)
    raw = float(t["W_MSE_MPa2"])
    corrected = raw * (1 - rho * rho) / (1 + amp * amp - 2 * amp * rho)
    same(t["rescaled_W_MSE_MPa2"], corrected, "Eq. 17", g, j)
for (j, g, k), r in base.items():
    same(
        r["full_MSE_MPa2"],
        float(r["within_MSE_MPa2"]) + float(r["grain_MSE_MPa2"]),
        "Earlier comparison",
        j,
        g,
        k,
    )
    if k == "pooled":
        for col in ["full_MSE_MPa2", "within_MSE_MPa2", "grain_MSE_MPa2", "cell_MSE_MPa2"]:
            same(
                r[col],
                mean(float(base[j, g, t][col]) for t in ["20261", "20262", "20263"]),
                "Three fits",
                j,
                g,
                col,
            )
print("Checks passed:", passed)
print(
    "First pair of fits (20261). Tensor MSE, MPa^2. Positive percentages favour the grain-to-voxel model."
)
print("Texture          CNN      G-V   Lower field MSE    Field wins    Within-grain wins")
for g in textures + ["strong", "all"]:
    print(
        f"{g:10s} {mse(g,'CNN'):9.3f} {mse(g,'GV'):8.3f} {pct(g):12.2f}% {e[g,field]['lower_GV_MSE_count']:12s} {e[g,wt]['lower_GV_MSE_count']:>14s}"
    )
print("Matched geometries.  Full reduction, centred reduction, contributions in MPa^2")
for t in textures[2:]:
    g = "matched_" + t
    centered = 100 * (delta(g, bt) + delta(g, wt)) / (mse(g, "CNN", bt) + mse(g, "CNN", wt))
    print(
        f"{t:9s} {pct(g):7.2f}%    {centered:7.2f}%     cell {delta(g,mu):.3f}, grain contrast {delta(g,bt):.3f}, local {delta(g,wt):.3f}"
    )
g = "matched_C110"
z = [float(c[g, j, bt]["P22_MSE_MPa2"]) for j in models]
print(
    "C110. P22 share of reduction in contrast MSE       %5.1f%%"
    % ((z[0] - z[1]) / 9 / delta(g, bt) * 100)
)
print(
    "C100. Correlation of slip scale and grain stress at 0.03125%% and 0.125%% strain: %.3f, %.3f"
    % tuple(float(stats["C100", i]["r_S_stress"]) for i in ("20", "80"))
)
print(
    "Mean terminal upper-tail overlap, CNN and G-V: %.2f%% and %.2f%%"
    % tuple(float(tails["all", j]["terminal_overlap"]) * 100 for j in models)
)


"""The numerical comparisons in the mechanics and repeat-fit sections."""
import json
import csv
from pathlib import Path
from math import isclose, fsum, isfinite
from statistics import mean

from figure_paths import SOURCE as parent

store = parent / "plotted"


def readcsv(code):
    with next(parent.glob(str(code) + "_*.csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def raw(name):
    return json.loads((store / (name + ".json")).read_text(encoding="utf-8"))


total_mech = 0


def agreement(a, b, rtol=1e-9, atol=2e-9):
    global total_mech
    a, b = float(a), float(b)
    assert isfinite(a) and isfinite(b) and isclose(a, b, rel_tol=rtol, abs_tol=atol), (a, b)
    total_mech += 1


mech = raw("mechanics")
lat = raw("lateral")
s = raw("repeats")
o = raw("order")
test = {}
for row in readcsv("11"):
    assert int(row["maps"]) == 36
    key = (row["texture"], row["control"], float(row["value"]), row["quantity"])
    x = float(row["estimate"])
    lo = float(row["lower_95"])
    hi = float(row["upper_95"])
    assert key not in test and 0 <= lo <= x <= hi
    i = mech[row["control"]].index(key[2])
    item = mech["groups"][key[0]]
    block = (
        item
        if key[3] in ("load_strain_percent", "macro_P11")
        else item["same_load" if key[1] == "knots_MPa" else "same_extension"]
    )
    for r, t in zip([x, lo, hi], block[key[3]][i]):
        agreement(r, t)
    test[key] = x
assert len(test) == 198


def value(c, t, k, field):
    return test[c, t, k, field]


for key, num in [("e_percent", 1.0), ("knots_MPa", 70.0)]:
    ratios = [
        value("C110", key, num, field) / value("C100", key, num, field) for field in ("W11", "BT")
    ]
    print("C110 / C100.", key, num, "RMS W11 %.3f, transverse grain contrast %.3f" % tuple(ratios))
p = {(row["texture"], row["quantity"]): float(row["estimate"]) for row in readcsv("12")}
for k in ("C100", "C110", "C111"):
    z = lat["groups"][k]
    for metric in (
        "eta",
        "measured",
        "std_eta",
        "std_measured",
        "r",
        "mae",
        "mae_ideal",
        "reverse_all",
        "reverse_high",
        "median_gap",
        "n_better",
    ):
        a = z[metric]
        agreement(p[k, metric], a[0] if isinstance(a, list) else a)
    agreement(p[k, "n_B22_gt_B33"], mech["groups"][k]["B22_larger_n"][-1])
    agreement(z["bt"][-1], test[k, "e_percent", 1.0, "BT"])
    agreement(z["w11"][-1], test[k, "e_percent", 1.0, "W11"])
    agreement(z["p11"][-1], test[k, "e_percent", 1.0, "macro_P11"])
    agreement(z["reversal"][0][-1], p[k, "reverse_all"])
print(
    "C110. Estimated and simulated lateral shares %.2f%% and %.2f%%"
    % (100 * p["C110", "eta"], 100 * p["C110", "measured"])
)
fits = {}
for row in readcsv("13"):
    g, k, seed = row["group"], row["quantity"], row["seed"]
    h, c, delta, ratio = [
        float(row[v]) for v in ("GV_MSE_MPa2", "CNN_MSE_MPa2", "decrease_MPa2", "reduction_percent")
    ]
    assert min(h, c) > 0 and (g, k, seed) not in fits
    agreement(c - h, delta)
    agreement(100 * (c - h) / c, ratio)
    fits[g, k, seed] = [h, c, delta, ratio]
    x = s["groups"][g]
    a = s["metrics"].index(k)
    if seed == "pooled":
        for i in range(3):
            agreement(mean(fits[g, k, str(z)][i] for z in s["seeds"]), fits[g, k, seed][i])
        agreement(x["pooled_gain"][a], ratio)
        for i, v in enumerate(("lower_percent", "upper_percent")):
            agreement(x["pooled_gain_ci"][a][i], row[v])
        agreement(x["allseedwins"][a], row["wins_all_seeds"])
    else:
        b = s["seeds"].index(int(seed))
        for i, j in enumerate([h, c]):
            agreement(j, x["seed_mse"][b][i][a])
        agreement(x["wins"][b][a], row["wins_this_seed"])
assert len(fits) == len(s["groups"]) * len(s["metrics"]) * 4
for key, group in s["groups"].items():
    for i, seed in enumerate(["20261", "20262", "20263", "pooled"]):
        d = lambda k: fits[key, k, seed]
        for col in range(3):
            agreement(d("full")[col], d("macro")[col] + d("B")[col] + d("W")[col])
            agreement(d("grain")[col], d("macro")[col] + d("B")[col])
            agreement(d("centered")[col], d("B")[col] + d("W")[col])
        if key == "paired_C110":
            share = 100 * d("P22_B")[2] / (9 * d("B")[2])
            agreement(share, group["pooled_p22share"] if i == 3 else group["seed_p22share"][i])
        if key.startswith("paired"):
            for j, k in enumerate(["macro", "B", "W"]):
                agreement(
                    100 * d(k)[2] / d("full")[2],
                    group["scale_share"][j] if i == 3 else group["seed_share"][i][j],
                )
    if key in ("all", "strong", "paired_C100", "paired_C110", "paired_C111"):
        print(
            "%-13s Full / local MSE reduction %6.2f%% and %6.2f%%" % (key, d("full")[3], d("W")[3])
        )
for row in readcsv("14"):
    c, seed, mod = row["texture"], row["seed"], row["model"]
    d = {k: float(row[k]) for k in o["metrics"]}
    tp, fp, fn, tn = [
        d[k] for k in ("true_reversal", "false_reversal", "missed_reversal", "true_no_reversal")
    ]
    agreement(tp + fp + fn + tn, 1.0)
    agreement(tp + fp, d["reversed_model"])
    agreement(tp + fn, d["reversed_reference"])
    agreement(tp + fn, p[c, "reverse_all"])
    agreement(d["recall"], tp / (tp + fn))
    agreement(d["precision"], tp / (tp + fp))
    agreement(d["jac_reversal"], tp / (tp + fp + fn))
    assert d["ties"] >= 0
    agreement(
        d["rank_agreement_elastic"] + d["rank_agreement_final"] - 2 * d["agreement_both_states"],
        fp + fn,
    )
    first = s["groups"]["paired_" + c]
    ordv = (
        first["pooled_order"]
        if seed == "pooled"
        else first["order_reversal"][s["seeds"].index(int(seed))]
    )
    agreement(d["reversed_model"], ordv[1 if mod == "GV" else 2])
sel = readcsv("15")
for seed, record in zip(s["seeds"], s["audit"]):
    for label, m in [("GV", "H"), ("CNN", "CNN")]:
        scores = [r for r in sel if int(r["seed"]) == seed and r["model"] == label]
        assert [int(r["update"]) for r in scores] == [0, 18000, 36000, 54000]
        for j, r in enumerate(scores):
            agreement(r["equal_texture_MSE_MPa2"], record["validation"][m][j])
        assert sum(int(r["selected"]) for r in scores) == 1
        assert min(scores, key=lambda r: float(r["equal_texture_MSE_MPa2"]))["selected"] == "1"
        agreement(record["checkpoints"][m], next(r["update"] for r in scores if int(r["selected"])))
print("Additional numerical checks passed:", total_mech)
