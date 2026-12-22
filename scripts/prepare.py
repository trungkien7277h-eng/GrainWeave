"""Prepare a restricted sample from a user-supplied DAMASK result."""
from pathlib import Path
import argparse
import numpy as np
from features import construct, tessellation, orientations
from sampling import INDEX as SELECT, GROUPS, GRID, require


def grain_means(state, grain, grain_count):
    counts = np.bincount(grain.ravel(), minlength=grain_count)
    require(len(counts) == grain_count and np.all(counts > 0), "Missing or out-of-range grain")
    means = np.stack(
        [
            np.stack(
                [
                    np.bincount(grain.ravel(), weights=frame[..., c].ravel(), minlength=grain_count)
                    / counts
                    for c in range(39)
                ],
                -1,
            )
            for frame in state
        ]
    ).astype(np.float32)
    return means, (counts / counts.sum()).astype(np.float32)


def restricted_fields(native, grid):
    require(
        native.shape[1:4] == (2 * grid,) * 3 and native.shape[-1] == 39,
        "Unexpected native state shape",
    )
    # Historical float64 block mean then float32 cast, unchanged for dynamic n.
    return (
        native.astype(np.float64)
        .reshape(len(native), grid, 2, grid, 2, grid, 2, 39)
        .mean((2, 4, 6))
        .astype(np.float32)
    )


def state_frame(p, f, fp, xi, fp0, xi0, grid):
    shape = (grid,) * 3
    return np.concatenate(
        (
            p.reshape(*shape, 9) / 1e8,
            ((f - np.eye(3)) * 100).reshape(*shape, 9),
            ((fp - fp0) * 100).reshape(*shape, 9),
            (xi - xi0) / 1e6,
        ),
        axis=-1,
    ).astype(np.float32)


def write_case(path, bank, state):
    """Write PF18 fields and grain-average 39-channel targets, in encoded units."""
    g = len(bank["volume"])
    n = GRID[g]
    require(state.shape == (65, n, n, n, 39) and np.isfinite(state).all(), "Invalid state")
    averages, volume = grain_means(state, bank["grain"], g)
    require(np.allclose(volume, bank["volume"]), "Inconsistent volume")
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    np.savez(path / "initial.npz", **bank)
    np.save(path / "fields.npy", state[..., :18].astype(np.float32), allow_pickle=False)
    np.save(path / "means.npy", averages, allow_pickle=False)


def extract(raw, grain, q, out):
    """Import the native 2n grid from one aligned single-phase DAMASK job."""
    import damask

    bank = construct(grain, q)
    n = grain.shape[0]
    ns = 2 * n
    result = damask.Result(raw)
    require(
        len(result.times) == 161
        and np.allclose(result.times, np.arange(0, 641, 4) / 128, atol=1e-10),
        "Raw output cadence mismatch",
    )
    chosen = result.view(increments=SELECT.tolist())
    require(
        len(chosen.increments) == 65 and np.allclose(chosen.times, SELECT / 128),
        "Selected loading states mismatch",
    )
    placed = {name: chosen.place(name) for name in ("P", "F", "F_p", "xi_sl")}
    state = []
    for i, increment in enumerate(chosen.increments):
        for result_field in placed.values():
            require(
                not np.ma.is_masked(result_field[increment]), "Missing values in single-phase field"
            )
        p, f, fp = [
            np.asarray(placed[name][increment]).reshape(ns, ns, ns, 3, 3, order="F")
            for name in ("P", "F", "F_p")
        ]
        xi = np.asarray(placed["xi_sl"][increment]).reshape(ns, ns, ns, 12, order="F")
        if i == 0:
            fp0, xi0 = fp.copy(), xi.copy()
        native = state_frame(p, f, fp, xi, fp0, xi0, ns)
        state.append(restricted_fields(native[None], n)[0])
    write_case(out, bank, np.stack(state))


def setup_case(out, material, loading, g, group, geometry_seed, orientation_seed):
    """Create inputs only, from a one-phase user material and one-step load template."""
    from copy import deepcopy
    import yaml, damask

    mat = yaml.safe_load(Path(material).read_text(encoding="utf-8"))
    schedule = yaml.safe_load(Path(loading).read_text(encoding="utf-8"))
    require(len(schedule["loadstep"]) == 1, "One monotonic load step required")
    step = schedule["loadstep"][0]
    step["discretization"] = dict(t=5.0, N=640)
    step["f_out"] = 4
    prototype = mat["material"][0]
    require(
        len(prototype["constituents"]) == 1 and len(mat["phase"]) == 1, "Expected a single phase"
    )
    grain = tessellation(g, geometry_seed)
    q = orientations(group, g, orientation_seed)
    mat["material"] = []
    for orientation in q:
        entry = deepcopy(prototype)
        entry["constituents"][0]["O"] = orientation.tolist()
        mat["material"].append(entry)
    native = grain.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    damask.GeomGrid(material=native, size=np.ones(3)).save(out / "geom.vti")
    np.save(out / "grain.npy", grain, allow_pickle=False)
    np.save(out / "orientation.npy", q, allow_pickle=False)
    for name, doc in [("material", mat), ("load", schedule)]:
        (out / (name + ".yaml")).write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    make = commands.add_parser("setup")
    make.add_argument("out", type=Path)
    make.add_argument("material", type=Path)
    make.add_argument("loading", type=Path)
    make.add_argument("--grains", type=int, choices=list(GRID), required=True)
    make.add_argument("--group", choices=GROUPS, required=True)
    make.add_argument("--geometry-seed", type=int, required=True)
    make.add_argument("--orientation-seed", type=int, required=True)
    read = commands.add_parser("extract")
    read.add_argument("source", type=Path)
    read.add_argument("out", type=Path)
    read.add_argument("--result", default="sim.hdf5")
    a = parser.parse_args()
    if a.mode == "setup":
        setup_case(
            a.out, a.material, a.loading, a.grains, a.group, a.geometry_seed, a.orientation_seed
        )
    else:
        extract(
            a.source / a.result,
            np.load(a.source / "grain.npy", allow_pickle=False),
            np.load(a.source / "orientation.npy", allow_pickle=False),
            a.out,
        )
