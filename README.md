# GrainWeave

**Grain-to-voxel learning for stress localisation in polycrystals**

[中文介绍](README.zh-CN.md) · [Methods and data conventions](METHODS.md) · [Training and evaluation](WORKFLOWS.md) · [MIT licence](LICENSE)

Two neighbouring grains may carry different mean stresses even under the same macroscopic load. Within either grain, the stress can vary sharply near an interface. GrainWeave separates these two contributions so that a local correction cannot silently change the load carried by a grain.

The model takes a periodic FCC microstructure and a point on a prescribed monotonic tensile path. It first estimates the mean mechanical state of each grain. A small periodic decoder then reconstructs the local variation of the first Piola–Kirchhoff stress **P** and deformation gradient **F**. Subtracting the grain mean of each residual makes the interface between scales directly testable.

```text
  Geometry and orientations  ──▶  Static voxel encoder  ──▶  Pool within each grain
               │                                                       │
               ▼                                                       ▼
  Crystal and shape descriptors  ───────▶  Grain-state network  ◀──  Load coordinate
                                                   │
                                   Predicted grain means of P and F
                                                   │
                                      Broadcast to each voxel
                                           │              │
     Static voxel descriptors ──▶ Periodic decoder        │
                                           │              │
                                  Zero-mean residual      │
                                           └────── + ─────┘
                                                   │
                                        3D fields of P and F
```

## Try it on a synthetic microstructure

Use Python 3.10 or newer and a compatible PyTorch build. Run these commands at the repository root.

```bash
git clone https://github.com/trungkien7277h-eng/GrainWeave.git
cd GrainWeave
python -m pip install -r requirements.txt
python scripts/example.py --grains 10 --group C110
python scripts/tests.py
```

The example generates a periodic Voronoi aggregate in memory. It checks three load states, reports the maximum discrepancy between the prescribed and reconstructed grain means and verifies the orthogonal stress-error decomposition. The readout layers are randomised for this check. No weights, solver installation or research data are needed. The numbers printed by the demo measure numerical consistency only.

## What is included

| Part | Entry points |
| --- | --- |
| Periodic geometry, orientations, rotated cubic elasticity, FCC slip and morphology descriptors | [features.py](scripts/features.py), [prepare.py](scripts/prepare.py) |
| Grain-state predictor and mean-preserving decoder | [grain_to_voxel.py](scripts/grain_to_voxel.py), [voxel_model_v1.py](scripts/voxel_model_v1.py) |
| Direct 3D CNN, FNO, periodic U-Net, CNN with grain supervision, uniform conditioning control | [baselines.py](scripts/baselines.py) |
| Grouped folds, staged learning, fine-tuning and inference | [dataset.py](scripts/dataset.py), [train.py](scripts/train.py), [predict.py](scripts/predict.py) |
| Stress partition, local alignment, upper-tail overlap, paired comparisons | [metrics.py](scripts/metrics.py), [analysis.py](scripts/analysis.py), [compare.py](scripts/compare.py) |
| Optional reconstruction of scientific plates from separately supplied summaries | [Figure guide](figures/README.md) |

The model kernels and scientific reductions are accompanied by a portable data loader and command-line tools. The tests exercise the three supported grain/grid pairs, gradient propagation, geometry isolation and agreement of the real spectral layer with a complex FFT.

## Scope

The training protocol targets periodic FCC aggregates under a fixed monotonic path. Predictions are conditioned on load independently at each state. A grain-mean constraint alone does not enforce mechanical equilibrium. Changes in grain count and voxel resolution are coupled in the supplied grid definitions.

Only code, configuration, documentation and synthetic examples are distributed here. Simulation fields, fitted normalisations, training checkpoints, numerical result tables and manuscript files are excluded. To work with new data, follow the [workflow guide](WORKFLOWS.md). The figure scripts have separate input requirements.

## Licence

The original software is distributed under the [MIT licence](LICENSE). External dependencies and DAMASK are distributed separately under their own licences.
