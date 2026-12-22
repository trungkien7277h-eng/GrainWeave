"""End-to-end test using a temporary synthetic dataset in a chosen scratch directory."""
import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from example import write_fixture
from train import Experiment
from predict import infer
from metrics import compare_models


def check(parent):
    with tempfile.TemporaryDirectory(prefix="grainweave-toy-", dir=parent) as folder:
        t = Path(folder)
        data = t / "toy"
        write_fixture(data)

        def run(k, action="train", fold=6, init=None):
            out = t / ("small" if init is None else "warm")
            a = SimpleNamespace(
                data=data,
                config=data / "tiny.json",
                seed=20261,
                kind=k,
                fold=fold,
                out=out,
                action=action,
                device="cpu",
                init=init,
                field_norm=None,
            )
            ex = Experiment(a)
            try:
                getattr(ex, action)()
                print("synthetic", action, k, fold, ex.route, "ok", flush=True)
                if action == "test":
                    return json.loads((ex.folder / "test-metrics.json").read_text())["per_case"]
            finally:
                ex.dataset.close()

        for j in range(7):
            run("grain", fold=j)
        run("grain", fold=0, init=t / "small")
        for k in ("CNN", "H"):
            run(k)
        h = run("H", "test")
        c = run("CNN", "test")
        assert "paired_centers" in compare_models(h, c)
        for kind in ("H", "CNN"):
            cid = str(h[0]["case_id"])
            ans = infer(t / "small", data / cid / "initial.npz", kind, frames=[0, 32, 64])
            ref = np.load(
                t / "small" / ("field-" + kind) / "test-predictions" / (cid + ".npy"),
                allow_pickle=False,
            )
            np.testing.assert_allclose(
                ans["field18"][..., :9], ref[[0, 32, 64]], rtol=1.0e-4, atol=2.0e-6
            )
        run("CNN", init=t / "small")
    assert not t.exists()
    print("Synthetic pipeline and temporary file cleanup passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scratch", type=Path, help="Existing writable directory with at least 1 GB of free space"
    )
    torch.set_num_threads(2)
    check(parser.parse_args().scratch)
