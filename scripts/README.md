# GrainWeave scripts

Run these entry points from the repository root with Python 3.10 or newer.

| Entry point | Purpose |
| --- | --- |
| `python scripts/example.py` | Check the grain-to-voxel interface on a synthetic periodic aggregate. |
| `python scripts/tests.py` | Test the models, gradients, split rules and Fourier implementation. |
| `python scripts/prepare.py --help` | Prepare solver inputs or import a compatible DAMASK result. |
| `python scripts/train.py --help` | Fit a grain model or field model, or evaluate a selected checkpoint. |

See [Methods and data conventions](../METHODS.md) for tensor order, normalisation and the fold protocol.
