"""Minibatch sampling from prepared, geometry-grouped records (no case data)."""
from collections import defaultdict
import numpy as np

INDEX = np.r_[np.arange(0, 129, 4), np.arange(144, 641, 16)].astype(np.int64)
FIT_ROWS = np.flatnonzero(
    ((INDEX <= 128) & (INDEX % 8 == 0)) | ((INDEX > 128) & ((INDEX - 128) % 32 == 0))
)
TIME = INDEX / 128.0
GRID = {10: 12, 20: 16, 30: 18}
GROUPS = ("random", "weak", "C100", "C110", "C111")


def require(cond, message):
    if not cond:
        raise ValueError(message)


def make_schedule(records, kind, steps, batch, fold=6, seed=20261):
    require(
        kind in ("grain", "field") and steps > 0 and batch > 0 and 0 <= fold <= 6,
        "Invalid schedule request",
    )
    require(steps >= 5, "Five-domain schedule requires at least five steps")
    rng = np.random.default_rng(seed + (1000 if kind == "grain" else 4000))
    samples = defaultdict(list)
    group_steps = np.full(5, steps // 5, np.int64)
    group_steps[: steps % 5] += 1
    for group, steps_per_group in zip(GROUPS, group_steps):
        pools = [
            np.array(
                sorted(
                    r["case_id"]
                    for r in records
                    if r["split"] == "train"
                    and r["group"] == group
                    and r["grain_count"] == g
                    and (fold == 6 or r["fold"] != fold)
                ),
                np.int64,
            )
            for g in GRID
        ]
        sizes = np.asarray([len(p) for p in pools])
        require(sizes.sum() > 0, "Empty training group " + group)
        desired = steps_per_group * sizes / sizes.sum()
        assigned = np.floor(desired).astype(np.int64)
        extra = int(steps_per_group - assigned.sum())
        assigned[np.argsort(-(desired - assigned), kind="stable")[:extra]] += 1
        for g, pool, number in zip(GRID, pools, assigned):
            if number:
                samples[g].append(rng.choice(pool, size=int(number) * batch))
    batches = []
    for g in GRID:
        if samples[g]:
            slots = np.concatenate(samples[g])
            rng.shuffle(slots)
            batches.append(slots.reshape(-1, batch))
    draws = np.concatenate(batches)
    rng.shuffle(draws, axis=0)
    frames = rng.choice(FIT_ROWS, size=draws.shape)
    require(draws.shape == (steps, batch), "Unbalanced schedule")
    return draws, frames
