"""Paired, geometry-blocked comparison of two sets of held-out predictions."""
from collections import defaultdict
import argparse
import json
from pathlib import Path

import numpy as np
from sampling import GROUPS, require
from metrics import METRICS


def resample(rows, draws, seed):
    """Resample geometry blocks within grain count and available texture set."""
    rng = np.random.default_rng(seed)
    geo = np.array([r["geometry_id"] for r in rows])
    count = np.array([r["grain_count"] for r in rows])
    group = np.array([r["group"] for r in rows])
    strata = defaultdict(list)
    for key in np.unique(geo):
        same = np.flatnonzero(geo == key)
        require(len(set(count[same])) == 1, "A geometry appeared on different grids")
        strata[(count[same[0]], tuple(sorted(group[same])))].append(same)
    a = np.concatenate(
        [
            np.asarray(v)[rng.integers(len(v), size=(draws, len(v)))].reshape(draws, -1)
            for _, v in sorted(strata.items())
        ],
        axis=1,
    )
    wt = np.zeros(a.shape)
    np.add.at(wt, (np.arange(len(wt))[:, None], a), 1 / a.shape[1])
    return wt


def paired(candidate, baseline, draws=10000, seed=20261216):
    require(draws > 0, "Positive bootstrap sample count required")

    def collect(runs):
        by_seed = {}
        identity = None
        for result in runs:
            s = result["seed"]
            require(s not in by_seed, "Duplicate seed")
            rows = sorted(result["per_case"], key=lambda r: r["case_id"])
            require(
                rows and all(r["split"] == "test" and r["frames"] == 65 for r in rows),
                "Test trajectories required",
            )
            idx = [(r["case_id"], r["geometry_id"], r["grain_count"], r["group"]) for r in rows]
            require(len(set(i[0] for i in idx)) == len(idx), "Repeated case")
            key = (result["inputs"], idx)
            require(identity is None or identity == key, "Unmatched predictions within model")
            identity = key
            by_seed[s] = np.array([[r["metrics"][m] for m in METRICS] for r in rows])
        require(
            by_seed and len({(r["model"], r["route"]) for r in runs}) == 1,
            "One route and model per side required",
        )
        return identity, by_seed, rows

    ia, a, rows = collect(candidate)
    ib, b, _ = collect(baseline)
    require(ia == ib and set(a) == set(b), "Need matched inputs, cases and seeds")
    values = np.stack([np.stack([a[s], b[s]], axis=1) for s in sorted(a)]).mean(axis=0)
    require(np.isfinite(values).all() and (values >= 0).all(), "Invalid MSE")
    out = {}
    geom = {g: {r["geometry_id"] for r in rows if r["group"] == g} for g in GROUPS}
    paired_centres = set.intersection(*(geom[g] for g in GROUPS[2:]))
    groups = {
        k: [
            i
            for i, r in enumerate(rows)
            if k == "all" or k == r["group"] or (k == "strong" and r["group"] in GROUPS[2:])
        ]
        for k in ("all", "strong", *GROUPS)
    }
    for k in GROUPS[2:]:
        groups["paired_" + k] = [i for i in groups[k] if rows[i]["geometry_id"] in paired_centres]
    for key, ids in groups.items():
        if not ids:
            continue
        subset = [rows[i] for i in ids]
        weights = resample(subset, draws, seed)
        v = values[ids]
        avg = v.mean(0)
        boot = (weights @ v.reshape(len(ids), -1)).reshape(draws, 2, len(METRICS))
        entry = {"trajectories": len(ids), "geometries": len({r["geometry_id"] for r in subset})}
        for j, m in enumerate(METRICS):
            x, y = avg[:, j]
            ci = None
            if (boot[:, 1, j] > 0).all() and entry["geometries"] > 1:
                ci = np.percentile(100 * (1 - boot[:, 0, j] / boot[:, 1, j]), [2.5, 97.5]).tolist()
            entry[m] = dict(
                candidate=float(x),
                baseline=float(y),
                reduction_percent=float(100 * (1 - x / y)) if y > 0 else None,
                bootstrap_percentile_95=ci,
            )
        out[key] = entry
    return dict(
        candidate=candidate[0]["model"],
        baseline=baseline[0]["model"],
        candidate_route=candidate[0]["route"],
        baseline_route=baseline[0]["route"],
        seeds=sorted(a),
        draws=draws,
        bootstrap_seed=seed,
        groups=out,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", type=Path, nargs="+", required=True)
    p.add_argument("--baseline", type=Path, nargs="+", required=True)
    p.add_argument("--draws", type=int, default=10000)
    a = p.parse_args()

    def read(paths):
        return [json.loads(f.read_text(encoding="utf-8")) for f in paths]

    print(
        json.dumps(paired(read(a.candidate), read(a.baseline), a.draws), indent=2, allow_nan=False)
    )
