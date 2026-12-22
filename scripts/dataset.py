"""Portable, geometry-grouped trajectory store. No remote I/O."""
from collections import defaultdict, OrderedDict
import hashlib
import json
from pathlib import Path
import numpy as np
from sampling import GRID, GROUPS, INDEX, make_schedule, require

SCALE_ROWS = np.flatnonzero(np.isin(INDEX, [128, 256, 384, 512, 640]))
FEATURE_KEYS = ("grain", "volume", "base", "stiffness21", "static")
GRAIN_STATS = dict(static_mean=12, static_std=12, c21_mean=21, c21_std=21, scale=39)
FIELD_STATS = dict(
    static_mean=12,
    static_std=12,
    extra_mean=21,
    extra_std=21,
    grain_mean=18,
    grain_std=18,
    residual_scale=18,
)


def norm_from_json(path, kind):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for k, n in (GRAIN_STATS if kind == "grain" else FIELD_STATS).items():
        a = np.asarray(
            obj[k],
            np.float32
            if k in ("scale", "residual_scale", "grain_mean", "grain_std")
            else np.float64,
        )
        require(a.shape == (n,) and np.isfinite(a).all(), f"Bad normalization vector {k}")
        if k.endswith(("std", "scale")):
            require((a > 0).all(), f"Nonpositive scale {k}")
        out[k] = a
    return out


def validate_manifest(records):
    require(isinstance(records, list) and records, "A JSON array of cases is required")
    ids = set()
    splits = {}
    for r in records:
        cid, geom = r["case_id"], r["geometry_id"]
        require(
            type(cid) is int and 0 <= cid < 2**63 and cid not in ids,
            "Duplicate or invalid case_id",
        )
        require(type(geom) is int and geom >= 0, "Invalid geometry_id")
        ids.add(cid)
        require(
            r["split"] in ("train", "val", "test") and r["group"] in GROUPS, "Invalid group/split"
        )
        require(type(r["grain_count"]) is int and r["grain_count"] in GRID, "Invalid grain count")
        require(
            type(r["fold"]) is int
            and (r["fold"] in range(6) if r["split"] == "train" else r["fold"] == -1),
            "Invalid fold",
        )
        key = (r["split"], r["fold"], r["grain_count"])
        require(splits.setdefault(geom, key) == key, "Geometry crosses partitions, folds or grids")
    for split in ("train", "val", "test"):
        require(
            {r["group"] for r in records if r["split"] == split} == set(GROUPS),
            f"This schedule requires all five groups in {split}",
        )


def geometry_digest(grain):
    """Insensitive to permutation of the integer grain labels."""
    _, first, inv = np.unique(grain.ravel(), return_index=True, return_inverse=True)
    canonical = np.argsort(np.argsort(first))[inv].astype("u1")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def moment(values):
    x = np.asarray(values, dtype=np.float64).reshape(-1, values.shape[-1])
    return (np.int64(len(x)), x.sum(axis=0), np.einsum("ij,ij->j", x, x))


def stats(items, floor):
    sizes, sums, squares = zip(*items)
    avg = np.sum(sums, axis=0) / sum(sizes)
    std = np.sqrt(np.maximum(0, np.sum(squares, axis=0) / sum(sizes) - avg**2))
    return avg, np.maximum(std, floor)


class MixedData:
    def __init__(self, path, seed=20261, allow_test=False):
        self.path = Path(path)
        self.seed = seed
        self.cache = OrderedDict()
        self.allow_test = allow_test
        records = json.loads((self.path / "manifest.json").read_text(encoding="utf-8-sig"))
        validate_manifest(records)
        self.records = {r["case_id"]: r for r in sorted(records, key=lambda x: x["case_id"])}
        groups = defaultdict(list)
        grids = {}
        inverses = {}
        checksum = hashlib.sha256(json.dumps(self.records, sort_keys=True).encode())
        for cid, r in self.records.items():
            g = r["grain_count"]
            n = GRID[g]
            with np.load(self.path / str(cid) / "initial.npz", allow_pickle=False) as f:
                row = {k: f[k] for k in FEATURE_KEYS}
            grain = row["grain"]
            require(
                grain.shape == (n, n, n)
                and grain.dtype.kind in "iu"
                and np.array_equal(np.unique(grain), np.arange(g)),
                "Invalid voxel membership",
            )
            require(
                row["volume"].shape == (g,)
                and np.allclose(
                    np.bincount(grain.ravel().astype(int)) / grain.size,
                    row["volume"],
                    atol=1.0e-7,
                    rtol=0,
                ),
                "Volume mismatch",
            )
            require(
                row["base"].shape == (g, 46)
                and row["stiffness21"].shape == (g, 21)
                and row["static"].shape == (n, n, n, 12),
                "Bad initial feature dimensions",
            )
            signature = geometry_digest(grain)
            geo = r["geometry_id"]
            require(
                grids.setdefault(geo, signature) == signature
                and inverses.setdefault(signature, geo) == geo,
                "Geometry IDs and canonical label maps disagree",
            )
            for k, a in row.items():
                require(np.isfinite(a).all(), f"Invalid input {k}")
                checksum.update(a.tobytes())
            groups[g].append((cid, row))
        self.fingerprint = checksum.hexdigest()
        self.banks = {}
        self.where = {}
        for g, rows in groups.items():
            ids = [cid for cid, _ in rows]
            self.banks[g] = {k: np.stack([row[k] for _, row in rows]) for k in FEATURE_KEYS}
            self.banks[g]["case_id"] = np.asarray(ids, dtype=np.int64)
            self.where.update({cid: (g, j) for j, cid in enumerate(ids)})

    def ids(self, split, fold=None):
        require(
            split in ("train", "val", "test") and fold in (None, 0, 1, 2, 3, 4, 5, 6),
            "Invalid split/fold",
        )
        return [
            r["case_id"]
            for r in self.records.values()
            if r["split"] == split and (split != "train" or fold in (None, 6) or r["fold"] != fold)
        ]

    def predict_ids(self, fold):
        require(0 <= fold <= 6, "Invalid fold")
        return (
            self.ids("val") + self.ids("test")
            if fold == 6
            else [
                r["case_id"]
                for r in self.records.values()
                if r["split"] == "train" and r["fold"] == fold
            ]
        )

    def schedule(self, kind, steps, batch, fold=6):
        return make_schedule(self.records.values(), kind, steps, batch, fold, self.seed)

    def close(self):
        """Drop references to memory maps, including on Windows."""
        self.cache.clear()

    def _load(self, cid, kind):
        row = self.records[cid]
        require(
            row["split"] != "test" or self.allow_test, "Test labels reserved for final evaluation"
        )
        require(kind in ("means", "fields"), "Unknown label type")
        if (cid, kind) in self.cache:
            self.cache.move_to_end((cid, kind))
            return self.cache[(cid, kind)]
        g = row["grain_count"]
        shape = (65, g, 39) if kind == "means" else (65, GRID[g], GRID[g], GRID[g], 18)
        a = np.load(self.path / str(cid) / (kind + ".npy"), mmap_mode="r", allow_pickle=False)
        require(a.shape == shape and a.dtype == np.float32, f"Invalid {kind} array for {cid}")
        self.cache[(cid, kind)] = a
        if len(self.cache) > 48:
            self.cache.popitem(last=False)
        return a

    def labels(self, ids, frames, kind="fields"):
        require(
            len(ids) == len(frames) > 0 and np.all(np.isin(frames, np.arange(65))),
            "Invalid frame request",
        )
        out = np.stack([self._load(int(c), kind)[int(t)] for c, t in zip(ids, frames)])
        require(np.isfinite(out).all(), "Non-finite label")
        return out

    def fit_norm(self, fold=6, field=False):
        """Fold-local grain statistics or a shared new-data field normalization."""
        require(not field or fold == 6, "Field statistics use the complete training pool")
        moments = defaultdict(list)
        for cid in self.ids("train", fold=fold):
            g, i = self.where[cid]
            bank = self.banks[g]
            means = self._load(cid, "means")[SCALE_ROWS]
            moments["target"].append(moment(means))
            moments["static"].append(moment(bank["static"][i]))
            moments["c21"].append(moment(bank["stiffness21"][i]))
            if field:
                vox = self._load(cid, "fields")[SCALE_ROWS]
                broad = means[:, bank["grain"][i], :18]
                moments["residual"].append(moment(vox - broad))
        require(len(moments["target"]) > 0, "Empty fitting partition")
        out = {}
        out["static_mean"], out["static_std"] = stats(moments["static"], 1e-5)
        prefix = "extra" if field else "c21"
        out[prefix + "_mean"], out[prefix + "_std"] = stats(moments["c21"], 1e-5)
        avg, std = stats(moments["target"], 0.02)
        if field:
            out.update(
                grain_mean=avg[:18].astype(np.float32),
                grain_std=std[:18].astype(np.float32),
                residual_scale=stats(moments["residual"], 1.0e-5)[1].astype(np.float32),
            )
        else:
            out["scale"] = std.astype(np.float32)
        require(all(np.isfinite(v).all() for v in out.values()), "Invalid training statistics")
        return out
