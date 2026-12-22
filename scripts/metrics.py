"""P9 field-error decomposition and paired reporting for mixed voxel grids.

Inputs use the model's encoded first Piola stress, P/(1e8 Pa).
All reductions operate in float64; reported MSE uses MPa².
"""
import math
from collections import defaultdict

import numpy as np


GROUPS = ("random", "weak", "C100", "C110", "C111")
CENTERS = GROUPS[2:]
METRICS = ("full_P9_MSE_MPa2", "local_P9_MSE_MPa2", "grain_P9_MSE_MPa2")
RMSE_KEYS = tuple(key.replace("MSE_MPa2", "RMSE_MPa") for key in METRICS)


class CaseAccumulator:
    """Compute a trajectory from successive time blocks, in chronological order."""

    def __init__(self, grain):
        ids = np.asarray(grain)
        if ids.dtype.kind not in "iu" or ids.size == 0:
            raise ValueError("Expected integer grain IDs on a nonempty grid")
        self.ids = ids.reshape(-1).astype(np.int64)
        unique, self.counts = np.unique(self.ids, return_counts=True)
        if not np.array_equal(unique, np.arange(len(unique))):
            raise ValueError("Grain IDs must be contiguous from zero")
        self.order = np.argsort(self.ids, kind="stable")
        self.starts = np.r_[0, np.cumsum(self.counts)[:-1]]
        self.grains = len(unique)
        self.voxels = self.ids.size
        self.per_frame = []
        self.interface_defect = 0.0
        self.interface_error = []
        self.has_interface = None

    def _fields(self, value):
        array = np.asarray(value)
        if (
            array.ndim < 3
            or array.shape[0] == 0
            or array.shape[-1] < 9
            or math.prod(array.shape[1:-1]) != self.voxels
        ):
            raise ValueError(
                f"Expected time by {self.voxels} voxels by >=9 channels, got {array.shape}"
            )
        return array.reshape(array.shape[0], self.voxels, array.shape[-1])

    def _means(self, array):
        sums = np.add.reduceat(array[:, self.order, :], self.starts, axis=1, dtype=np.float64)
        return sums / self.counts[None, :, None]

    def update(self, pred, truth, coarse=None):
        pred, truth = self._fields(pred), self._fields(truth)
        if pred.shape[0] != truth.shape[0]:
            raise ValueError("Different numbers of predicted and reference frames")
        has_interface = coarse is not None
        if self.has_interface is not None and has_interface != self.has_interface:
            raise ValueError("Missing grain prediction in part of a trajectory")
        self.has_interface = has_interface
        if has_interface:
            coarse = np.asarray(coarse)
            if coarse.shape[0] != pred.shape[0] or coarse.shape[-1] < 9:
                raise ValueError("Invalid coarse-field shape")
            if coarse.ndim != 3 or coarse.shape[1] != self.grains:
                coarse = self._fields(coarse)

        # Eight frames bound temporary allocations at the largest supported grid.
        for start in range(0, len(pred), 8):
            block = slice(start, start + 8)
            p = pred[block, :, :9].astype(np.float64)
            y = truth[block, :, :9].astype(np.float64)
            error = p - y
            condition = self._means(error)
            fluctuation = error - condition[:, self.ids, :]
            full = np.mean(error**2, axis=(1, 2)) * 1e4
            local = np.mean(fluctuation**2, axis=(1, 2)) * 1e4
            grain = (
                np.mean(
                    np.sum(condition**2 * self.counts[None, :, None], axis=1) / self.voxels,
                    axis=1,
                )
                * 1e4
            )
            if not np.isfinite(full).all() or not np.allclose(
                full, local + grain, rtol=1e-8, atol=1e-8
            ):
                raise ValueError("Nonfinite field or inconsistent P9 decomposition")
            self.per_frame.extend(np.column_stack((full, local, grain)).tolist())
            if has_interface:
                channels = min(pred.shape[-1], coarse.shape[-1], 18)
                interface = coarse[block, :, :channels].astype(np.float64)
                if interface.shape[1] != self.grains:
                    interface = self._means(interface)
                field_mean = self._means(pred[block, :, :channels])
                defect = float(np.max(np.abs(field_mean - interface)))
                if not math.isfinite(defect) or defect >= 2e-5:
                    raise ValueError(
                        f"Final field no longer preserves grain prediction ({defect:g})"
                    )
                self.interface_defect = max(self.interface_defect, defect)
                e = interface[:, :, :9] - self._means(y)
                imse = (e**2 * self.counts[None, :, None]).sum(1).mean(1) * (1e4 / self.voxels)
                self.interface_error.extend(imse.tolist())

    def finish(self, record, model=None, variant=None):
        if not self.per_frame:
            raise ValueError("Empty evaluation trajectory")
        if int(record.get("grain_count", self.grains)) != self.grains:
            raise ValueError("Evaluation grain count differs from geometry")
        error = np.asarray(self.per_frame, np.float64)
        mse = error.mean(0).tolist()
        metrics = dict(zip(METRICS, mse))
        metrics.update(zip(RMSE_KEYS, map(math.sqrt, mse)))
        if self.has_interface:
            metrics["grain_interface_P9_MSE_MPa2"] = float(np.mean(self.interface_error))
            metrics["grain_interface_vs_field_mean_max_encoded"] = self.interface_defect
        metrics["per_time_full_P9_MSE_MPa2"] = error[:, 0].tolist()
        metrics["per_time_local_P9_MSE_MPa2"] = error[:, 1].tolist()
        group = record.get("group")
        if group is None:
            group = record["center"] if record["texture"] == "strong" else record["texture"]
        if group not in GROUPS:
            raise ValueError(f"Unknown group {group!r}")
        return dict(
            case_id=int(record["case_id"]),
            geometry_id=int(record["geometry_id"]),
            group=group,
            split=record["split"],
            grain_count=self.grains,
            frames=len(error),
            model=model,
            variant=variant,
            metrics=metrics,
        )


def metric_row(record, pred, truth, grain, model=None, variant=None, coarse=None):
    acc = CaseAccumulator(grain)
    acc.update(pred, truth, coarse)
    return acc.finish(record, model, variant)


def means(rows):
    """Equal trajectory weights, independent of spatial resolution."""
    if not rows:
        raise ValueError("Cannot average an empty group")
    values = np.array([[row["metrics"][key] for key in METRICS] for row in rows], dtype=np.float64)
    if not np.isfinite(values).all() or np.min(values) < 0.0:
        raise ValueError("Invalid error in subgroup")
    mse = values.mean(0).tolist()
    stats = dict(zip(METRICS, mse))
    stats.update(zip(RMSE_KEYS, map(math.sqrt, mse)))
    return dict(cases=len(rows), geometries=len({r["geometry_id"] for r in rows}), metrics=stats)


def _equal_groups(groups):
    mse = [float(np.mean([group["metrics"][k] for group in groups])) for k in METRICS]
    return {**dict(zip(METRICS, mse)), **dict(zip(RMSE_KEYS, map(math.sqrt, mse)))}


def _by_geometry(rows):
    by_geometry = defaultdict(list)
    for row in rows:
        by_geometry[row["geometry_id"]].append(row)
    stats = _equal_groups([means(part) for part in by_geometry.values()])
    return dict(cases=len(rows), geometries=len(by_geometry), metrics=stats)


def groups_summary(rows):
    """Five-group selection plus case-, geometry-, and grain-size summaries."""
    group_rows = {g: [row for row in rows if row["group"] == g] for g in GROUPS}
    out = {g: means(group_rows[g]) for g in GROUPS}
    strong = [r for r in rows if r["group"] in CENTERS]
    out.update(
        all_case_weighted=means(rows),
        all_geometry_equal_weight=_by_geometry(rows),
        five_group_equal_weight=_equal_groups([out[g] for g in GROUPS]),
        strong_case_weighted=means(strong),
        strong_geometry_equal_weight=_by_geometry(strong),
        strong_center_equal_weight=_equal_groups([out[g] for g in CENTERS]),
    )
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row["grain_count"], row["group"])].append(row)
    out["by_grain_count_and_texture"] = {
        f"G{g}-{group}": means(rs) for (g, group), rs in sorted(buckets.items())
    }
    out["paired_centers"] = {}
    for grain_count in sorted({r["grain_count"] for r in strong}):
        sets = [{r["geometry_id"] for r in buckets[grain_count, c]} for c in CENTERS]
        common = set.intersection(*sets)
        if common:
            paired = {}
            for c in CENTERS:
                subset = [r for r in buckets[grain_count, c] if r["geometry_id"] in common]
                if len(subset) != len(common):
                    raise ValueError(
                        f"Duplicated center trajectory for a paired G{grain_count} geometry"
                    )
                paired[c] = means(subset)
            out["paired_centers"][f"G{grain_count}"] = dict(geometries=len(common), centers=paired)
    return out


def selection_score(rows):
    """Historical five-group macro validation MSE; select the earliest strict minimum."""
    if not rows or any(row["split"] not in ("val", "validation") for row in rows):
        raise ValueError("Checkpoint selection requires validation rows only")
    return groups_summary(rows)["five_group_equal_weight"][METRICS[0]]


def _comparison(h, cnn):
    if (h["cases"], h["geometries"]) != (cnn["cases"], cnn["geometries"]):
        raise ValueError("Unmatched evaluation sets")
    a, b = h["metrics"], cnn["metrics"]
    reduction = {k: 100 * (1 - a[k] / b[k]) if b[k] > 0 else None for k in METRICS}
    return dict(
        cases=h["cases"], geometries=h["geometries"], H=a, CNN=b, mse_reduction_percent=reduction
    )


def compare_models(h_rows, cnn_rows):
    def identity(rows):
        ids = [
            (r["case_id"], r["geometry_id"], r["group"], r["grain_count"], r["split"], r["frames"])
            for r in rows
        ]
        if len({i[0] for i in ids}) != len(ids) or any(i[-2] != "test" or i[-1] != 65 for i in ids):
            raise ValueError("Test comparison needs unique cases with 65 frames")
        return sorted(ids)

    if identity(h_rows) != identity(cnn_rows):
        raise ValueError(
            "H and CNN predictions use different test cases, frame counts or group labels"
        )
    h, c = groups_summary(h_rows), groups_summary(cnn_rows)
    groups = (
        "random",
        "weak",
        "strong_case_weighted",
        *CENTERS,
        "all_case_weighted",
        "all_geometry_equal_weight",
        "strong_geometry_equal_weight",
    )
    out = {"groups": {g: _comparison(h[g], c[g]) for g in groups}}
    out["by_grain_count_and_texture"] = {
        g: _comparison(val, c["by_grain_count_and_texture"][g])
        for g, val in h["by_grain_count_and_texture"].items()
    }
    out["paired_centers"] = {
        k: {
            g: _comparison(group["centers"][g], c["paired_centers"][k]["centers"][g])
            for g in CENTERS
        }
        for k, group in h["paired_centers"].items()
    }
    return out
