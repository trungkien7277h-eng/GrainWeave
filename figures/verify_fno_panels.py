"""Rebuild the FNO comparisons in Fig. 8 and the Supplementary Information from separately supplied summary files."""
import csv, math, statistics as st, json
from pathlib import Path
from figure_paths import SOURCE as root


def rows(num):
    (p,) = root.glob("%02d_*.csv" % num)
    with p.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def read(name):
    return json.loads(
        (root / "plotted" / ("comparison_" + name + ".json")).read_text(encoding="utf-8-sig")
    )


def idx(num, *names):
    rr = rows(num)
    cur = {tuple(r[n] for n in names): r for r in rr}
    assert len(rr) == len(cur)
    return cur


count = 0


def close(x, y, tol=4.0e-8):
    global count
    assert math.isclose(float(x), float(y), abs_tol=tol, rel_tol=5.0e-9), (x, y)
    count += 1


def score(z):
    return float(z["MSE_MPa2"])


e = idx(18, "group", "fit", "model", "quantity")
f = idx(20, "group", "fit", "model")
t = idx(30, "centre", "seed", "baseline")
c = idx(31, "centre", "term", "baseline", "component")
orders = idx(32, "centre", "seed", "model")
grid = idx(33, "grains", "centre", "baseline")
p = read("partition")
v = read("diagnostics")
assert len(t) == 24 and len(c) == 270 and len(orders) == 36 and len(grid) == 18
assert p["model"] == ["GV", "CNN", "FNO"] and v["models"] == p["model"]
assert len(v["strain_percent"]) == 65
parts = ["P%d%d" % (i, j) for i in range(1, 4) for j in range(1, 4)]
for centre in ["C100", "C110", "C111"]:
    pop = "paired_" + centre
    for j, base in enumerate(["CNN", "FNO"]):
        for k, term in enumerate(p["quantity"]):
            z = [c[centre, term, base, u] for u in parts]
            assert all(r["seed"] == "20261" and r["geometries"] == "36" for r in z)
            for a, row in enumerate(z):
                v0 = (float(row["baseline_MSE"]) - float(row["GV_MSE"])) / 9
                close(v0, row["decrease_per_nine"])
                close(v0, p["components"][centre]["x"][j][k][a])
                if term == "full":
                    close(
                        v0,
                        sum(
                            float(c[centre, q, base, parts[a]]["decrease_per_nine"])
                            for q in ["macro", "B", "W"]
                        ),
                    )
            close(st.mean(float(x["baseline_MSE"]) for x in z), score(e[pop, "20261", base, term]))
            close(st.mean(float(x["GV_MSE"]) for x in z), score(e[pop, "20261", "GV", term]))
            close(
                sum(float(x["decrease_per_nine"]) for x in z),
                p["repeats"][centre]["delta"][0][j][k],
            )
            if k >= 2:
                close(
                    sum(float(x["decrease_per_nine"]) for x in z),
                    v["time"][centre]["diff"][j][k - 2],
                )
            if term == "B":
                for name, model in [("baseline", base), ("GV", "GV")]:
                    z0 = sum(
                        float(c[centre, term, base, u][name + "_MSE"])
                        for u in ("P22", "P23", "P32", "P33")
                    )
                    close(math.sqrt(z0), t[centre, "20261", base][name + "_Bperp_RMSE"])
        for seed in ["20261", "20262", "20263", "pooled"]:
            row = t[centre, seed, base]
            gain = 100 * (
                1 - (float(row["GV_Bperp_RMSE"]) / float(row["baseline_Bperp_RMSE"])) ** 2
            )
            close(gain, row["Bperp_gain_pct"])
            close(
                float(e[pop, seed, base, "B"]["P22_MSE_MPa2"]) / 9
                - float(e[pop, seed, "GV", "B"]["P22_MSE_MPa2"]) / 9,
                row["P22_in_B_decrease_MPa2"],
            )
            close(
                score(e[pop, seed, base, "B"]) - score(e[pop, seed, "GV", "B"]),
                row["B_decrease_MPa2"],
            )
            if centre == "C110":
                close(
                    100 * float(row["P22_in_B_decrease_MPa2"]) / float(row["B_decrease_MPa2"]),
                    row["P22_fraction_pct"],
                )
            if seed == "pooled":
                for m in ["GV", "baseline"]:
                    for q in ["_Bperp_RMSE", "_terminal_Bperp_RMS"]:
                        close(
                            math.sqrt(
                                st.mean(
                                    float(t[centre, str(s), base][m + q]) ** 2 for s in p["seeds"]
                                )
                            ),
                            row[m + q],
                        )
                close(gain, p["repeats"][centre]["gain"][j][6])
            else:
                close(gain, p["repeats"][centre]["gains"][int(seed) - 20261][j][6])
        z = [grid[str(n), centre, base] for n in [10, 20, 30]]
        for col, model in [("baseline_full", base), ("GV_full", "GV")]:
            close(st.mean(float(r[col]) for r in z), score(e[pop, "20261", model, "full"]))
        for r in z:
            close(100 * (1 - float(r["GV_full"]) / float(r["baseline_full"])), r["decrease_pct"])
            assert float(r["lo"]) <= float(r["decrease_pct"]) <= float(r["hi"])
    for j, m in enumerate(p["model"]):
        r = orders[centre, "pooled", m]
        for fld in ("joint", "reference", "predicted", "elastic_agreement", "final_agreement"):
            close(st.mean(float(orders[centre, str(s), m][fld]) for s in p["seeds"]), r[fld])
        for fld, den in [("recall", "reference"), ("precision", "predicted")]:
            close(float(r["joint"]) / float(r[den]), r[fld])
        for i, fld in enumerate(
            [
                "reference",
                "predicted",
                "elastic_agreement",
                "final_agreement",
                "joint",
                "recall",
                "precision",
            ]
        ):
            close(100 * float(r[fld]), v["order"][centre][j][i])
for texture in ["random", "weak", "C100", "C110", "C111"]:
    for j, m in enumerate(p["model"]):
        z = f[texture, "20261", m]
        s = v["space"][texture]
        close(z["amplitude"], s["summary"][j][1])
        close(z["rho"], s["summary"][j][2])
        close(z["top5_overlap"], s["tail"][j][0])
        close(
            st.mean(float(w) ** 2 for w in v["strain_curves"][texture]["within"][j]),
            e[texture, "20261", m, "W"]["P11_MSE_MPa2"],
        )
for g in p["full"]:
    for j, m in enumerate(p["model"]):
        for i, k in enumerate(p["quantity"]):
            z = e[g, "20261", m, k]
            d = p["full"][g]
            for key, tag in [
                ("MSE_MPa2", "err"),
                ("MAE_MPa", "mae"),
                ("P11_RMSE_MPa", "ax"),
                ("tensor_R2", "r2"),
                ("P11_R2", "ax_r2"),
            ]:
                close(z[key], d[tag][j][i])
print("Cross-checked %d component, trajectory, contrast and pooling identities." % count)
for key in ("C110", "C111"):
    print(
        key,
        "pooled transverse MSE reductions (%)",
        [
            (base, round(float(t[key, "pooled", base]["Bperp_gain_pct"]), 1))
            for base in ("CNN", "FNO")
        ],
    )
