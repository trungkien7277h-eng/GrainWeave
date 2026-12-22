"""Inference from initial features and a trained run. No labels or manifest needed."""
import argparse
from pathlib import Path
import numpy as np
import torch
from train import metadata, digest
from dataset import FEATURE_KEYS, norm_from_json
from sampling import INDEX, GRID, require
from grain_to_voxel import GrainCore
from baselines import HIERARCHICAL, DIRECT, field_model


def restore(folder, model, device):
    info = metadata(folder / "done.json")
    require(info["model"] == model, "Unexpected checkpoint type")
    require(digest(folder / "normalization.json") == info["norm_sha256"], "Normalization changed")
    norm = norm_from_json(folder / "normalization.json", model)
    if model == "grain":
        path = folder / "final.pt"
        require(info["fold"] == 6 and digest(path) == info["weight_sha256"], "Invalid full teacher")
        core = GrainCore(norm, device, info["seed"])
    else:
        path = folder / "best.pt"
        require(digest(path) == info["selected_sha256"], "Selected weights changed")
        core = field_model(model, norm, device, info["seed"])
    core.load_checkpoint(path)
    core.eval()
    return core, info


@torch.no_grad()
def infer(root, initial, kind, device="cpu", frames=None, batch=4):
    root = Path(root)
    frames = np.arange(len(INDEX)) if frames is None else np.asarray(frames)
    require(
        frames.ndim == 1
        and len(frames) > 0
        and frames.dtype.kind in "iu"
        and ((frames >= 0) & (frames < len(INDEX))).all()
        and batch > 0,
        "Invalid inference request",
    )
    with np.load(initial, allow_pickle=False) as f:
        bank = {k: f[k][None] for k in FEATURE_KEYS}
    grain = bank["grain"][0]
    g = bank["volume"].shape[-1]
    require(
        grain.dtype.kind in "iu"
        and grain.shape == (GRID[g],) * 3
        and np.array_equal(np.unique(grain), np.arange(g)),
        "Invalid grain map",
    )
    require(
        np.allclose(
            bank["volume"][0],
            np.bincount(grain.ravel().astype(int)) / grain.size,
            atol=1.0e-7,
            rtol=0,
        ),
        "Inconsistent volumes",
    )
    require(all(np.isfinite(v).all() for v in bank.values()), "Invalid initial features")
    field, info = restore(root / ("field-" + kind), kind, device)
    state = None
    if kind in HIERARCHICAL:
        folder = root / "grain-fold6"
        require(
            digest(folder / "done.json") == info["teachers"][6], "Teacher/decoder pairing changed"
        )
        teacher, _ = restore(folder, "grain", device)
        state = teacher.predict(bank, np.zeros(len(frames), int), frames)
    pieces = []
    for start in range(0, len(frames), batch):
        sl = slice(start, start + batch)
        u = frames[sl]
        cond = state[sl, :, :18] if state is not None else None
        full, _, _ = field.predict(bank, np.zeros(len(u), int), u, cond)
        pieces.append(full.cpu().numpy())
    pf = np.concatenate(pieces)
    require(np.isfinite(pf).all(), "Nonfinite output")
    out = dict(increment=INDEX[frames], grain=grain, field18=pf)
    if state is not None:
        out["grain39"] = state.cpu().numpy()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("initial", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--kind", choices=[*HIERARCHICAL, *DIRECT], default="H")
    p.add_argument("--frames", type=int, nargs="+", help="Zero-based row indices (0 to 64)")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.device.startswith("npu"):
        import torch_npu
    fields = infer(a.run, a.initial, a.kind, a.device, a.frames)
    with a.output.open("xb") as stream:
        np.savez(stream, **fields)
