"""Small CPU-only invariant tests. All data are synthetic."""
import unittest
import numpy as np
import torch
import fno3d as fn
from features import stiffness21, orientations, centers
from example import example, unit_scales, toy_case, toy_targets
from dataset import validate_manifest, geometry_digest
from sampling import make_schedule, GRID, GROUPS, FIT_ROWS
from grain_to_voxel import GrainCore, cell_condition
from baselines import field_model
from prepare import restricted_fields, grain_means
from train import lr_at
from metrics import metric_row, selection_score
from analysis import describe, overlap
from compare import paired


def fft_ref(x, wr, wi):
    # Independent complex FFT on synthetic data, including negative frequencies.
    z = np.fft.fftn(x.astype(np.float64), axes=(1, 2, 3))
    y = np.zeros_like(z)
    ix = tuple(fn.K.T)
    h = np.einsum("bkf,kfo->bko", z[(slice(None), *ix)], wr + 1j * wi)
    y[(slice(None), *ix)] = h
    y[(slice(None), *tuple(-fn.K[1:].T))] = h[:, 1:].conj()
    out = np.fft.ifftn(y, axes=(1, 2, 3))
    assert np.max(np.abs(out.imag)) < 1e-10
    return out.real


class Invariants(unittest.TestCase):
    def test_mixed_grids(self):
        for g in GRID:
            self.assertLess(example(g)["grain_mean_defect"], 2e-6)
        for group in GROUPS:
            q = orientations(group, 10, 777)
            np.testing.assert_allclose((q * q).sum(1), 1.0, atol=2.0e-7)
        for matrix in centers().values():
            np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-12)

    def test_membership_and_elasticity(self):
        case = toy_case()
        self.assertEqual(geometry_digest(case["grain"]), geometry_digest(9 - case["grain"]))
        c = stiffness21(np.array([[1.0, 0, 0, 0]]), backend="scipy")
        np.testing.assert_allclose(c[0, [0, 1, 15]], [1.0675, 0.6041, 0.2834], atol=1e-6)
        np.testing.assert_allclose(case["volume"].sum(), 1, atol=1e-6)
        x = np.arange(4**3 * 39, dtype=np.float32).reshape(1, 4, 4, 4, 39)
        np.testing.assert_allclose(
            restricted_fields(x, 2)[0, 0, 0, 0], x[0, :2, :2, :2].mean((0, 1, 2))
        )

    def test_split_guard_and_sampling(self):
        rec = [
            dict(
                case_id=10 * i + j,
                geometry_id=i,
                group=t,
                grain_count=10,
                split=s,
                fold=i if i < 6 else -1,
            )
            for i, s in enumerate(["train"] * 6 + ["val", "test"])
            for j, t in enumerate(GROUPS)
        ]
        validate_manifest(rec)
        a, b = make_schedule(rec, "grain", 50, 4, fold=3)
        self.assertTrue(np.isin(b, FIT_ROWS).all() and (a // 10 != 3).all() and (a // 10 < 6).all())
        np.testing.assert_array_equal(np.bincount((a % 10).ravel()), np.full(5, 40))
        rec[-1]["geometry_id"] = 0
        with self.assertRaises(ValueError):
            validate_manifest(rec)
        with self.assertRaises(ValueError):
            selection_score([dict(split="test")])

    def test_baselines_and_gradients(self):
        case = toy_case()
        bank = {k: v[None] for k, v in case.items()}
        s = unit_scales()
        teacher = GrainCore(s, "cpu")
        frames = [0, 64]
        rows = [0, 0]
        target = toy_targets(case, frames)
        means, vol = grain_means(target, case["grain"], 10)
        loss = teacher.loss(bank, rows, frames, means)
        loss.backward()
        self.assertGreater(float(teacher.network.head.p("grain_out.w").grad.abs().sum()), 0.0)
        condition = torch.tensor(means[..., :18], requires_grad=True)
        base = None
        for kind, count in [
            ("H", 5514),
            ("uniform", 5514),
            ("CNN", 47351),
            ("CNN39", 47624),
            ("UNet", 225330),
            ("FNO", fn.NPARAM),
        ]:
            net = field_model(kind, s, "cpu", scale39=s["scale"])
            self.assertEqual(sum(p.numel() for p in net.parameters()), count)
            cond = condition if kind in ("H", "uniform") else None
            with torch.no_grad():
                y, _, _ = net.predict(bank, rows, frames, cond)
            self.assertEqual(torch.count_nonzero(y[0]).item(), 0)
            if kind == "CNN":
                base = y.clone()
            if kind == "CNN39":
                torch.testing.assert_close(y, base, rtol=0, atol=0)
            loss = net.loss(bank, rows, frames, target[..., :18], cond, true_means=means)
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            self.assertTrue(all(torch.isfinite(p).all() for p in grads))
            self.assertGreater(sum(float(p.abs().sum()) for p in grads), 0.0)
            if kind == "CNN39":
                self.assertGreater(float(net.network.auxiliary_head.weight.grad.abs().sum()), 0.0)
        self.assertIsNone(condition.grad)
        self.assertEqual(lr_at("scratch", "CNN", 1, 54000), lr_at("scratch", "FNO", 1, 54000))

    def test_uniform_hook(self):
        x = torch.randn(2, 3, 3, 3, 51)
        out = cell_condition(None, (x, None, None, None, None))[0]
        m = x[..., :18].mean((1, 2, 3), keepdim=True)
        torch.testing.assert_close(out[..., :18], m.expand_as(out[..., :18]))
        torch.testing.assert_close(out[..., 18:], x[..., 18:])

    def test_stress_statistics(self):
        case = toy_case()
        y = toy_targets(case, np.arange(65))[..., :9].astype(np.float64)
        # Break lattice ties for the strictly order-preserving scaling test.
        y[..., 0] += np.random.default_rng(115).normal(0, 0.002, size=y[..., 0].shape)
        d = describe(y * 0.7, y, case["grain"])
        self.assertAlmostEqual(d["local_alignment"]["amplitude"], 0.7, places=6)
        self.assertAlmostEqual(d["local_alignment"]["rho"], 1.0, places=6)
        tied = overlap(np.ones(20), np.arange(20))
        self.assertTrue(tied["tie"])
        self.assertAlmostEqual(tied["fraction"], 0.05)
        self.assertFalse(d["terminal_P11"]["within"]["tie"])
        self.assertAlmostEqual(d["terminal_P11"]["within"]["fraction"], 1.0)
        reports = []
        for name, ratio in [("candidate", 0.8), ("baseline", 0.6)]:
            rows = [
                metric_row(
                    dict(case_id=k, geometry_id=k, split="test", group="C110"),
                    y * ratio,
                    y,
                    case["grain"],
                )
                for k in (1, 2)
            ]
            reports.append(
                [dict(seed=9, model=name, inputs="synthetic", route="scratch", per_case=rows)]
            )
        score = paired(*reports, draws=20)
        self.assertAlmostEqual(
            score["groups"]["all"]["full_P9_MSE_MPa2"]["reduction_percent"], 75.0, places=4
        )
        reports[1][0]["seed"] = 7
        with self.assertRaises(ValueError):
            paired(*reports, draws=20)

    def test_fourier_against_fft(self):
        torch.manual_seed(9)
        layer = fn.Spectral()
        x = np.random.default_rng(2).normal(size=(1, 12, 12, 12, fn.WIDTH)).astype(np.float32)
        with torch.no_grad():
            wr = layer.real.numpy().astype(float)
            wi = torch.cat((layer.z, layer.imag)).numpy().astype(float)
            ref = fft_ref(x, wr, wi)
            y = layer(torch.tensor(x.reshape(1, -1, fn.WIDTH)), fn.basis(12))
        np.testing.assert_allclose(y.numpy().reshape(x.shape), ref, rtol=2e-5, atol=3e-6)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
