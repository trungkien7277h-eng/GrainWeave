"""In-memory synthetic check, or write an optional miniature training fixture."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from features import construct, orientations, tessellation
from grain_to_voxel import GrainCore, FieldCore
from metrics import metric_row, METRICS
from prepare import write_case
from sampling import INDEX, GROUPS, GRID


def toy_case(g=10, group="C110", seed=71):
    grain = tessellation(g, seed)
    q = orientations(group, g, seed + 700)
    case = construct(grain, q, backend="scipy")
    return case


def toy_targets(case, frames):
    """Smooth polynomial test function, not a constitutive or equilibrium solution."""
    u = (INDEX[np.asarray(frames)] / 640).astype(np.float32)
    grain = case["grain"]
    x = case["base"][grain]
    wave = np.sin(2 * np.pi * case["static"][..., 4:7]).astype(np.float32)
    z = (x[..., :39] * 0.12 + np.tile(wave, 13) * 0.035).astype(np.float32)
    z[..., 0] += 0.6
    z[..., 9] += 0.4
    return (
        u[:, None, None, None, None] * z
        + u[:, None, None, None, None] ** 2 * 0.05 * case["static"][None, ..., 7:8]
    ).astype(np.float32)


def unit_scales():
    return dict(
        static_mean=np.zeros(12),
        static_std=np.ones(12),
        c21_mean=np.zeros(21),
        c21_std=np.ones(21),
        extra_mean=np.zeros(21),
        extra_std=np.ones(21),
        scale=np.ones(39),
        grain_mean=np.zeros(18),
        grain_std=np.ones(18),
        residual_scale=np.ones(18),
    )


def write_fixture(destination):
    """Six separate fit geometries plus one each for validation and testing."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    records = []
    for i in range(8):
        for j, group in enumerate(GROUPS):
            cid = 1 + 5 * i + j
            split = "train" if i < 6 else ("val" if i == 6 else "test")
            records.append(
                dict(
                    case_id=cid,
                    geometry_id=1 + i,
                    group=group,
                    grain_count=10,
                    split=split,
                    fold=i if i < 6 else -1,
                )
            )
            case = toy_case(10, group, 71 + i)
            write_case(destination / str(cid), case, toy_targets(case, np.arange(len(INDEX))))
    (destination / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    budget = {
        stage: {part: dict(steps=5, batch=2) for part in ("grain", "field")}
        for stage in ("scratch", "ft")
    }
    (destination / "tiny.json").write_text(json.dumps(budget, indent=2), encoding="utf-8")
    print("Synthetic test fixture written to", destination)


def example(g=10, group="C110"):
    """Exercise a nonzero interface despite the deliberately zero-initialised output layers."""
    case = toy_case(g, group)
    bank = {k: v[None] for k, v in case.items()}
    rows = np.zeros(3, dtype=int)
    frames = np.array([0, 32, 64])
    scales = unit_scales()
    teacher = GrainCore(scales, "cpu")
    decoder = FieldCore("H", scales, "cpu")
    rng = torch.Generator().manual_seed(42)
    with torch.no_grad():
        # Randomise just the readouts for a nontrivial test. Never used in training.
        for name in ("macro_out.w", "grain_out.w"):
            teacher.network.head.p(name).normal_(std=0.04, generator=rng)
        decoder.network.params["out_w"].normal_(std=0.04, generator=rng)
        state = teacher.predict(bank, rows, frames)
        field, coarse, residual = decoder.predict(bank, rows, frames, state[..., :18])
    field, coarse, residual = [x.numpy() for x in (field, coarse, residual)]
    means = np.stack(
        [field[:, case["grain"] == i].mean(1, dtype=np.float64) for i in range(g)], axis=1
    )
    defect = float(np.max(np.abs(means - state.numpy()[..., :18])))
    np.testing.assert_allclose(field, coarse + residual, atol=1e-7)
    np.testing.assert_allclose(means, state.numpy()[..., :18], atol=2e-6)
    assert np.count_nonzero(field[0]) == 0 and np.max(np.abs(residual[1:])) > 0
    record = dict(case_id=1, geometry_id=1, grain_count=g, split="synthetic", group=group)
    truth = toy_targets(case, frames)
    row = metric_row(record, field, truth, case["grain"], coarse=coarse)
    full, within, between = [row["metrics"][k] for k in METRICS]
    np.testing.assert_allclose(full, within + between, rtol=1.0e-8)
    return dict(
        example="synthetic only",
        group=group,
        grains=g,
        grid=GRID[g],
        grain_state=list(state.shape),
        voxel_field=list(field.shape),
        grain_mean_defect=defect,
        zero_load=True,
        error_decomposition=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grains", type=int, choices=list(GRID), default=10)
    parser.add_argument("--group", choices=GROUPS, default="C110")
    parser.add_argument("--write-fixture", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    if a.write_fixture:
        write_fixture(a.write_fixture)
    else:
        print(json.dumps(example(a.grains, a.group), indent=2))
