"""Field diagnostics in MPa. Inputs are encoded, channel-last, one case at a time."""
import numpy as np
from sampling import INDEX, require


def weights(window):
    if window == "states":
        return np.ones(65) / 65.0
    if window == "strain":
        d = np.diff(INDEX / 640.0)
        return 0.5 * (np.r_[0, d] + np.r_[d, 0])
    if window == "end":
        return np.eye(65)[-1]
    raise ValueError("Unknown integration rule")


def top(v, k):
    n = v.size
    h = np.partition(v, n - k)[n - k]
    above = v > h
    border = v == h
    rem = k - int(above.sum())
    b = int(border.sum())
    assert 1 <= rem <= b
    a = above.astype(float) + border * (rem / b)
    assert np.isclose(a.sum(), k)
    return a, b != rem


def overlap(y, p):
    """Total or within-grain upper tail of the terminal axial stress, fractional ties."""
    y, p = np.ravel(y), np.ravel(p)
    require(len(y) == len(p) > 0, "Mismatched fields")
    k = int(np.ceil(0.05 * len(y)))
    a, tie_a = top(y, k)
    b, tie_b = top(p, k)
    return dict(fraction=float(a @ b / k), tie=bool(tie_a or tie_b), k=k)


def pattern(truth_energy, prediction_energy, cross):
    """Obtain RMS ratio and alignment after pooling the three moments."""
    if min(truth_energy, prediction_energy) <= 0:
        return None
    amp = np.sqrt(prediction_energy / truth_energy)
    rho = cross / np.sqrt(truth_energy * prediction_energy)
    require(abs(rho) <= 1 + 1.0e-9, "Inconsistent moments")
    rho = np.clip(rho, -1.0, 1.0)
    pattern_term = truth_energy * (1 - rho * rho)
    scale_term = truth_energy * (amp - rho) ** 2
    return dict(
        amplitude=float(amp),
        rho=float(rho),
        pattern_MPa2=float(pattern_term),
        scale_MPa2=float(scale_term),
    )


def order_change(values, volume, ref=5):
    """Axial ordering changes from a chosen reference row, pair-volume weighted."""
    i, j = np.triu_indices(len(volume), 1)
    w = volume[i] * volume[j]
    gaps = values[:, i] - values[:, j]
    return (gaps[ref] * gaps < 0) @ (w / w.sum())


def describe(prediction, reference, grain, window="states"):
    """Component errors, terminal hotspots, and grain ordering for a 65-row trajectory."""
    ids = np.asarray(grain).ravel()
    require(
        ids.dtype.kind in "iu"
        and np.array_equal(np.unique(ids), np.arange(ids.max() + 1))
        and ids.max() > 0,
        "Expected at least two grains with contiguous indices",
    )
    wt = weights(window)
    counts = np.bincount(ids.astype(int))
    vol = counts / counts.sum()
    mat = (np.eye(len(counts))[ids] / counts).T.copy()

    def split(x):
        x = np.asarray(x)
        require(
            x.shape[0] == len(wt)
            and x.shape[-1] >= 9
            and tuple(x.shape[1:-1]) == tuple(grain.shape),
            "Expected a field on the grain grid with 65 frames and at least nine components",
        )
        f = x[..., :9].astype(np.float64).reshape(len(wt), len(ids), 9) * 100.0
        require(np.isfinite(f).all(), "Invalid stress field")
        gm = mat @ f
        coarse = gm[:, ids, :]
        macro = f.mean(1, keepdims=True)
        return (
            dict(full=f, grain=coarse, macro=macro, between=coarse - macro, within=f - coarse),
            gm,
        )

    y, gy = split(reference)
    p, gp = split(prediction)
    err = {k: wt @ np.mean((y[k] - p[k]) ** 2, axis=1) for k in y}
    np.testing.assert_allclose(
        err["full"], err["macro"] + err["between"] + err["within"], atol=1.0e-8
    )
    a, b = y["within"], p["within"]
    moments = [float(wt @ f.mean((1, 2))) for f in (a * a, b * b, a * b)]
    detail = pattern(*moments)
    if detail is not None:
        np.testing.assert_allclose(
            detail["pattern_MPa2"] + detail["scale_MPa2"], err["within"].mean(), atol=1.0e-8
        )
    return dict(
        window=window,
        MSE_MPa2={k: float(v.mean()) for k, v in err.items()},
        component_MSE_MPa2={k: v.tolist() for k, v in err.items()},
        local_moments=moments,
        local_alignment=detail,
        terminal_P11={k: overlap(y[k][-1, :, 0], p[k][-1, :, 0]) for k in ("full", "within")},
        reference_reversal=order_change(gy[..., 0], vol).tolist(),
        predicted_reversal=order_change(gp[..., 0], vol).tolist(),
    )


if __name__ == "__main__":
    import argparse, json
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", type=Path)
    p.add_argument("prediction", type=Path, help="P9 .npy from a test run")
    p.add_argument("--window", choices=["states", "strain", "end"], default="states")
    a = p.parse_args()
    with np.load(a.case / "initial.npz", allow_pickle=False) as bank:
        g = bank["grain"]
    y = np.load(a.case / "fields.npy", mmap_mode="r", allow_pickle=False)
    f = np.load(a.prediction, allow_pickle=False)
    print(json.dumps(describe(f, y, g, a.window), indent=2, allow_nan=False))
