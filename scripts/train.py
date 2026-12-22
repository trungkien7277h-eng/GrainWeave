"""Staged training, optional fine-tuning, model selection and held-out prediction."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from grain_to_voxel import GrainCore
from baselines import DIRECT, HIERARCHICAL, field_model
from dataset import MixedData, norm_from_json, geometry_digest
from metrics import metric_row, selection_score, groups_summary
from sampling import require

FRAMES = np.arange(65, dtype=np.int64)
DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "protocol.json"


def write_json(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_weights(path, weights):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(weights, tmp)
    tmp.replace(path)


def encoded(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def lr_at(route, kind, step, steps):
    if route == "ft":
        lo, hi, period = 2e-6, 2e-5, steps
    elif kind in DIRECT:
        lo, hi, period = 6e-5, 3e-4, 18000
    else:
        lo, hi, period = 2e-4, 1e-3, steps if kind == "grain" else 18000
    return lo + (hi - lo) * 0.5 * (1 + math.cos(math.pi * min(step - 1, period) / period))


def read_json(path):
    return Path(path).read_text(encoding="utf-8")


def metadata(path):
    return json.loads(read_json(path))


class Experiment:
    def __init__(self, args):
        self.kind, self.fold, self.seed = args.kind, args.fold, args.seed
        self.route = "ft" if args.init else "scratch"
        self.root = Path(args.out)
        self.device = torch.device(args.device)
        is_grain = self.kind == "grain"
        require(is_grain or self.fold == 6, "Only grain models accept a fold")
        require(args.action != "test" or not is_grain, "Use a field model for testing")
        self.folder = self.root / (f"grain-fold{self.fold}" if is_grain else "field-" + self.kind)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.dataset = MixedData(args.data, seed=self.seed, allow_test=args.action == "test")
        self.banks = self.dataset.banks
        self.where = self.dataset.where
        if self.kind == "UNet":
            require(
                30 not in self.banks, "The original two-pool U-Net needs grids divisible by four"
            )
        self.condition = {}
        self.held = list(map(int, self.dataset.predict_ids(self.fold))) if is_grain else []
        self.fit = self.dataset.ids("train", fold=self.fold)

        def signatures(ids):
            out = set()
            for c in ids:
                g, i = self.where[c]
                out.add(geometry_digest(self.banks[g]["grain"][i]))
            return sorted(out)

        self.fit_geometries = signatures(self.fit)
        require(
            not set(self.fit_geometries).intersection(signatures(self.held)),
            "Teacher training and prediction geometries overlap",
        )
        self.source = None
        recipe = metadata(args.config)[self.route]["grain" if is_grain else "field"]
        self.steps, self.batch = recipe["steps"], recipe["batch"]
        path = self.folder / "normalization.json"
        self.norm_path = path
        self.protocol = digest(Path(args.config))
        if args.init:
            require(args.field_norm is None, "Fine-tuning reuses the source normalization")
            original = Path(args.init) / self.folder.name
            old = metadata(original / "done.json")
            require(
                old["model"] == self.kind and old["fold"] == self.fold and old["seed"] == self.seed,
                "Pretraining model, fold or seed mismatch",
            )
            require(
                set(old["fit_geometries"]) <= set(self.fit_geometries),
                "Source fitting geometries must be included in this fitting split",
            )
            self.source = original / ("final.pt" if is_grain else "best.pt")
            key = "weight_sha256" if is_grain else "selected_sha256"
            require(
                digest(self.source) == old[key]
                and digest(original / "normalization.json") == old["norm_sha256"],
                "Frozen source changed",
            )
            stats = norm_from_json(original / "normalization.json", self.kind)
        elif args.action == "test":
            stats = norm_from_json(path, self.kind)
        elif args.field_norm is not None:
            require(not is_grain, "External field scales apply to field networks only")
            stats = norm_from_json(args.field_norm, self.kind)
        else:
            stats = self.dataset.fit_norm(self.fold, field=not is_grain)
        if path.exists():
            saved = norm_from_json(path, self.kind)
            require(
                all(np.array_equal(stats[k], saved[k]) for k in stats),
                "Changed normalization, use another output path",
            )
        else:
            require(args.action == "train", "Missing saved normalization")
            write_json(path, {k: v.tolist() for k, v in stats.items()})
        if is_grain:
            self.core = GrainCore(stats, self.device, self.seed)
        else:
            scale39 = None
            if self.kind == "CNN39" and args.action == "train":
                scale39 = self.dataset.fit_norm()["scale"]
            self.core = field_model(self.kind, stats, self.device, self.seed, scale39)
            if self.kind in HIERARCHICAL:
                self.load_conditions()
        if self.source is not None:
            self.core.load_checkpoint(self.source)

    def check_run(self, done):
        require(
            done["seed"] == self.seed
            and done["route"] == self.route
            and done["inputs"] == self.dataset.fingerprint
            and done["protocol"] == self.protocol,
            "Run identity mismatch: use a separate output directory for each dataset, seed and protocol",
        )

    def load_conditions(self):
        for fold in range(7):
            src = self.root / f"grain-fold{fold}"
            done = json.loads((src / "done.json").read_text())
            self.check_run(done)
            require(done["fold"] == fold and done["model"] == "grain", "Wrong teacher")
            if done["weight_sha256"] != digest(src / "final.pt"):
                raise ValueError("Frozen teacher checkpoint changed")
            expected = {int(i) for i in self.dataset.predict_ids(fold)}
            if {int(i) for i in done["conditions"]} != expected:
                raise ValueError("OOF/full conditions do not match data partition")
            for cid in expected:
                if cid in self.condition:
                    raise ValueError("Duplicate teacher prediction")
                p = src / "conditions" / f"{cid}.npy"
                if digest(p) != done["conditions"][str(cid)]:
                    raise ValueError("Frozen condition changed")
                self.condition[cid] = np.load(p, allow_pickle=False)
        if set(self.where) != set(self.condition):
            raise ValueError("Teacher interface incomplete")

    def inputs(self, ids):
        unique = {self.where[int(cid)][0] for cid in ids}
        if len(unique) != 1:
            raise ValueError("Batch mixes voxel grids")
        return self.banks[unique.pop()], np.asarray(
            [self.where[int(cid)][1] for cid in ids], np.int64
        )

    def conditions(self, ids, frames):
        if self.kind in HIERARCHICAL:
            return np.stack([self.condition[int(c)][int(t)] for c, t in zip(ids, frames)])
        return None

    def predict_grains(self):
        folder = self.folder / "conditions"
        folder.mkdir(exist_ok=True)
        hashes = {}
        self.core.network.eval()
        with torch.no_grad():
            for cid in self.held:
                ids = np.full(65, cid, dtype=np.int64)
                bank, slots = self.inputs(ids)
                pred = encoded(self.core.predict(bank, slots, FRAMES))[..., :18].copy()
                g = self.where[cid][0]
                if (
                    pred.shape != (65, g, 18)
                    or not np.isfinite(pred).all()
                    or np.max(np.abs(pred[0])) > 1e-5
                ):
                    raise ValueError(f"Invalid PF18 condition for {cid}")
                p = folder / f"{cid}.npy"
                np.save(p, pred.astype(np.float32))
                hashes[cid] = digest(p)
        return hashes

    def evaluate(self, split):
        self.core.network.eval()
        rows = []
        out = self.folder / "test-predictions"
        if split == "test":
            out.mkdir(exist_ok=True)
        with torch.no_grad():
            for cid in self.dataset.ids(split):
                cid = int(cid)
                ids = np.full(65, cid, dtype=np.int64)
                bank, slots = self.inputs(ids)
                predictions, coarse = [], []
                for start in range(0, 65, 8):
                    times = FRAMES[start : start + 8]
                    field, grain, _ = self.core.predict(
                        bank, slots[: len(times)], times, self.conditions(ids[: len(times)], times)
                    )
                    predictions.append(encoded(field))
                    if self.kind in HIERARCHICAL:
                        coarse.append(encoded(grain))
                y = np.concatenate(predictions)
                truth = self.dataset.labels(ids, FRAMES, kind="fields")
                row = metric_row(
                    self.dataset.records[cid],
                    y,
                    truth,
                    bank["grain"][slots[0]],
                    model=self.kind,
                    variant=self.route,
                    coarse=np.concatenate(coarse) if coarse else None,
                )
                if split == "test":
                    p = out / f"{cid}.npy"
                    np.save(p, y[..., :9].astype(np.float32))
                    row["prediction_sha256"] = digest(p)
                rows.append(row)
        self.core.network.train()
        return rows

    def train(self):
        ds, kind, folder = self.dataset, self.kind, self.folder
        if (folder / "done.json").exists():
            self.check_run(metadata(folder / "done.json"))
            raise FileExistsError("Already completed. Choose another output directory to repeat.")
        ids, frames = ds.schedule(
            kind="grain" if kind == "grain" else "field",
            steps=self.steps,
            batch=self.batch,
            fold=self.fold,
        )
        sched_hash = hashlib.sha256(ids.tobytes() + frames.tobytes()).hexdigest()
        scheme = dict(
            route=self.route,
            model=kind,
            fold=self.fold,
            steps=self.steps,
            batch=self.batch,
            seed=self.seed,
            inputs=ds.fingerprint,
            norm_sha256=digest(self.norm_path),
            protocol=self.protocol,
            fit_geometries=self.fit_geometries,
            teachers=[digest(self.root / f"grain-fold{j}" / "done.json") for j in range(7)]
            if self.condition
            else [],
            sampling_sha256=sched_hash,
            source_weight=str(self.source) if self.source is not None else None,
        )
        if self.source is not None:
            scheme["source_weight_sha256"] = digest(Path(self.source))
        if (folder / "plan.json").exists():
            require(
                metadata(folder / "plan.json") == scheme, "Recipe changed, use a fresh directory"
            )
        write_json(folder / "plan.json", scheme)
        optimizer = torch.optim.Adam(
            self.core.network.parameters(), lr=lr_at(self.route, kind, 1, self.steps), foreach=False
        )
        state_path = folder / "resume.pt"
        done = 0
        best = float("inf")
        chosen = None
        history = []
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            if state["scheme"] != scheme:
                raise ValueError("Existing optimizer state uses a different recipe")
            self.core.load_checkpoint(state_path)
            optimizer.load_state_dict(state["optimizer"])
            done, best, chosen, history = (
                state["step"],
                state["best"],
                state["chosen"],
                state["history"],
            )
        validation = {0, self.steps // 3, 2 * self.steps // 3, self.steps}

        def assess(step):
            nonlocal best, chosen
            vals = self.evaluate("val")
            score = float(selection_score(vals))
            if not math.isfinite(score):
                raise ValueError("Nonfinite validation full-field MSE")
            history.append(dict(step=step, score=score))
            write_json(folder / f"val-{step}.json", dict(step=step, score=score, per_case=vals))
            if score < best:
                best, chosen = score, step
                save_weights(
                    folder / "best.pt", dict(model=self.core.export_state(), step=step, score=score)
                )

        def snapshot(step):
            save_weights(
                state_path,
                dict(
                    scheme=scheme,
                    model=self.core.export_state(),
                    optimizer=optimizer.state_dict(),
                    step=step,
                    best=best,
                    chosen=chosen,
                    history=history,
                ),
            )

        if kind != "grain" and done == 0 and not history:
            assess(0)
            snapshot(0)
        start_step = done
        start = time.monotonic()
        self.core.network.train()
        for step in range(done + 1, self.steps + 1):
            c = ids[step - 1]
            t = frames[step - 1]
            bank, slots = self.inputs(c)
            target = ds.labels(c, t, kind="means" if kind == "grain" else "fields")
            optimizer.zero_grad(set_to_none=True)
            if kind == "grain":
                loss = self.core.loss(bank, slots, t, target)
            else:
                kwargs = (
                    {"true_means": ds.labels(c, t, kind="means")}
                    if kind in (*HIERARCHICAL, "CNN39")
                    else {}
                )
                loss = self.core.loss(bank, slots, t, target, self.conditions(c, t), **kwargs)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                self.core.network.parameters(), 1.0, foreach=False, error_if_nonfinite=True
            )
            for group in optimizer.param_groups:
                group["lr"] = lr_at(self.route, kind, step, self.steps)
            optimizer.step()
            if step in (1, 2, 5, 10) or step % 100 == 0 or step == self.steps:
                v = float(loss.detach().cpu())
                if not math.isfinite(v):
                    raise ValueError("Nonfinite optimization loss")
                write_json(
                    folder / "progress.json",
                    dict(
                        step=step,
                        steps=self.steps,
                        loss=v,
                        gradient_norm=float(gradient.detach().cpu()),
                        device=str(self.device),
                        seconds_per_step=(time.monotonic() - start) / (step - start_step),
                        updated=time.time(),
                    ),
                )
            if kind != "grain" and step in validation:
                assess(step)
            if step % 250 == 0 or step == self.steps or (kind != "grain" and step in validation):
                snapshot(step)
        save_weights(folder / "final.pt", dict(model=self.core.export_state(), step=self.steps))
        summary = dict(**scheme, weight_sha256=digest(folder / "final.pt"), finished=time.time())
        if kind == "grain":
            summary["conditions"] = self.predict_grains()
        else:
            summary.update(
                selected_step=chosen, selected_sha256=digest(folder / "best.pt"), validation=history
            )
        write_json(folder / "done.json", summary)

    def test(self):
        summary = json.loads((self.folder / "done.json").read_text())
        self.check_run(summary)
        require(
            summary["model"] == self.kind and summary["norm_sha256"] == digest(self.norm_path),
            "Model or normalization mismatch",
        )
        if self.condition:
            require(
                summary["teachers"]
                == [digest(self.root / f"grain-fold{j}" / "done.json") for j in range(7)],
                "Teacher inputs changed",
            )
        if (self.folder / "test-metrics.json").exists():
            raise FileExistsError("Final test already recorded")
        if digest(self.folder / "best.pt") != summary["selected_sha256"]:
            raise ValueError("Selected field weights changed")
        self.core.load_checkpoint(self.folder / "best.pt")
        rows = self.evaluate("test")
        if len(rows) != len(self.dataset.ids("test")) or len({r["case_id"] for r in rows}) != len(
            rows
        ):
            raise ValueError("Incomplete held-out readout")
        write_json(
            self.folder / "test-metrics.json",
            dict(
                model=self.kind,
                route=self.route,
                selected_step=summary["selected_step"],
                steps=self.steps,
                seed=self.seed,
                inputs=self.dataset.fingerprint,
                groups=groups_summary(rows),
                per_case=rows,
                selected_sha256=summary["selected_sha256"],
            ),
        )


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["train", "test"])
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kind", choices=["grain", *HIERARCHICAL, *DIRECT], required=True)
    p.add_argument("--init", type=Path, help="Previous complete run root, for fine-tuning")
    p.add_argument(
        "--field-norm", type=Path, help="Shared frozen field scales JSON fitted on training cases"
    )
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--seed", type=int, default=20261)
    p.add_argument("--fold", type=int, choices=range(7), default=6)
    p.add_argument("--device", required=True, help="For example cuda:0, npu:0 or cpu")
    a = p.parse_args()
    if a.device.startswith("npu"):
        import torch_npu
    experiment = Experiment(a)
    try:
        if a.action == "train":
            experiment.train()
        else:
            experiment.test()
    finally:
        experiment.dataset.close()
    print("Completed", a.action, experiment.folder)


if __name__ == "__main__":
    cli()
