# Running GrainWeave

[Overview](README.md) · [Model and units](METHODS.md)

## Start with the synthetic pipeline

The quick check needs no data files. For an end-to-end check, give the integration test an existing writable directory with at least 1 GB of free space. It generates a temporary fixture, runs short CPU checks and removes its temporary files on exit.

```bash
python scripts/example.py --grains 30 --group C111
python scripts/tests.py
python scripts/integration.py .
```

To inspect the data layout, use `python scripts/example.py --write-fixture toy`. This creates a **new** directory with 40 synthetic trajectories and a five-update smoke-test configuration in `toy/tiny.json`. The labels are simple functions of position, orientation and load. They have no constitutive meaning. The permanent fixture is optional.

## Bring a dataset

A directory called `data` in these examples contains the following files.

```text
data/
  manifest.json
  1/
    initial.npz
    fields.npy
    means.npy
  2/
    ...
```

The manifest is a JSON array. One training record, shown as a schema example, is

```json
{"case_id": 1, "geometry_id": 1, "group": "C110", "grain_count": 10, "split": "train", "fold": 0}
```

- Give each trajectory a distinct integer case ID. Keep the same geometry ID for all orientation assignments on the same voxel partition.
- Set `split` to `train`, `val` or `test`. Training folds are integers from 0 to 5. Other folds are -1. Geometries must stay within one split and one fold. The loader checks canonical voxel maps even when labels are permuted.
- The five-group protocol uses `random`, `weak`, `C100`, `C110` and `C111` in each partition. Every fitting subset must retain each group. Within a grain count, each geometry may have at most one trajectory per strong texture centre for the paired summaries.
- Keep data immutable within a run. The run fingerprint covers the manifest and initial features. It does not hash the response fields. Use a fresh run directory whenever labels or code change.

| File | Array layout |
| --- | --- |
| `initial.npz` | `grain[n,n,n]` integer IDs from 0 to G−1, `volume[G]`, `base[G,46]`, `stiffness21[G,21]`, `static[n,n,n,12]` |
| `fields.npy` | float32, shape `[65,n,n,n,18]`, encoded P and F |
| `means.npy` | float32, shape `[65,G,39]`, per-grain means of all encoded targets |

If the full restricted 39-channel field is already available, use `features.construct` and `prepare.write_case` to obtain these files. Study-specific fitted arrays are not part of this repository.

## Optional DAMASK preparation

The optional adapter requires a compatible DAMASK Python installation and PyYAML. The grid solver is separate. Provide your own material and load templates. The example assumes a single phase and one constituent per grain. The first material entry supplies the template for each constituent. Its orientation is replaced. Supply the phase properties, homogenisation choice, solver settings, boundary conditions and outputs in the template. Match the cubic stiffness in [features.py](scripts/features.py) to the chosen phase. The original feature convention is provided in [METHODS.md](METHODS.md).

```bash
python scripts/prepare.py setup case1 material.yaml load.yaml --grains 10 --group C110 --geometry-seed 71 --orientation-seed 771
cd case1
DAMASK_grid -g geom.vti -l load.yaml -m material.yaml -j sim
cd ..
python scripts/prepare.py extract case1 data/1
```

The setup uses a single 5 s load step with 640 increments and output every fourth increment. The importer expects spatially placed `P`, `F`, `F_p` and `xi_sl` fields, including the unloaded state and twelve slip resistances. Use `--result` to specify a different HDF5 filename. Confirm the spatial axis order, single-phase mapping and field conventions on your own solver output. The synthetic tests require no solver and do not validate a particular solver build.

## Train from scratch

The shell examples below use Bash. Use a compatible PyTorch build for your accelerator, and specify its device explicitly. Ascend devices also need a matching torch_npu installation. To exercise the example fixture, replace `data` with `toy`, set `--device cpu` and add `--config toy/tiny.json` to **every** train and test command. For a full study use the budgets in [protocol.json](protocol.json).

```bash
for k in 0 1 2 3 4 5 6; do
  python scripts/train.py train --kind grain --fold "$k" --data data --out runs/first --seed 20261 --device cuda:0
done
for model in H CNN FNO uniform; do
  python scripts/train.py train --kind "$model" --data data --out runs/first --seed 20261 --device cuda:0
done
```

Models in folds 0 through 5 produce conditions only for excluded training geometries. Fold 6 fits all training cases and supplies validation and test conditions using **only initial features and load**. H and uniform read the stored predictions and verify their digests. The direct models can run without grain checkpoints. `CNN39` adds grain targets during training. Use `UNet` only with compatible grids.

Grain statistics are fitted within each training fold. For a new dataset the portable field loader estimates shared static, elastic, grain and residual scales from the training split. The five target increments are 128, 256, 384, 512 and 640. These newly fitted field scales can differ from those of the original frozen experiments. For a shared, independently frozen reference use `--field-norm FILE` during field training. Supply a JSON object with arrays `static_mean` and `static_std` of length 12, `extra_mean` and `extra_std` of length 21, and `grain_mean`, `grain_std`, `residual_scale` of length 18. Only use statistics fitted on eligible training cases.

The optimiser, sampling digest and selection history are saved within the run. Repeating an interrupted training command resumes the last saved snapshot. Completed runs are protected against accidental retraining. Keep separate output directories for different seeds, source runs and configurations. Use only trusted local checkpoint files.

## Fine-tune and evaluate

For fine-tuning, repeat the training commands with a **new** output directory and `--init runs/first`. The source directory must use this repository's checkpoint structure. A grain model loads the corresponding fold's final weights and frozen normalisation. A field model loads the selected weights and normalisation. Source fitting geometries must be included in the new fitting partition. Preserve the source training and validation split when extending a dataset. A fine-tuning budget excludes the source training cost.

Once the protocol is fixed, use the test action for each trained field model. Supply the same `--init` and `--config` arguments as for training, if applicable.

```bash
for model in H CNN; do
  python scripts/train.py test --kind "$model" --data data --out runs/first --seed 20261 --device cuda:0
done
python scripts/compare.py --candidate runs/first/field-H/test-metrics.json --baseline runs/first/field-CNN/test-metrics.json
```

For paired repeated fits, pass multiple paths after each model flag. Pairing is by seed, case, geometry, grid and group. The same evaluated cases must be used on both sides. The model `H` is the grain-to-voxel candidate. The comparison reports signed percentage reductions in MSE and percentile intervals from resampling geometries. Reusing a test set to guide model changes makes subsequent evaluations exploratory.

## Predict without labels

```bash
python scripts/predict.py runs/first data/1/initial.npz output.npz --kind H --frames 0 32 64
```

Select zero-based retained frame rows, or omit `--frames` for all 65. The output holds solver increments, the grain map, encoded PF18 fields and, for H and uniform, the predicted 39-channel grain states. See [the channel table](METHODS.md) before converting to physical units. Output creation fails if the file already exists.

The test action also saves P9 predictions by case. For the synthetic fixture, case 36 belongs to the test split. With a compatible completed run, the following command computes the stress partition and terminal upper-tail overlap.

```bash
python scripts/analysis.py toy/36 demo-run/field-H/test-predictions/36.npy --window states
```

Replace the two paths with your own matching case and prediction. Use `strain` or `end` to change the weighting window. The separate [figure scripts](figures/README.md) use study-specific input formats and cannot reconstruct the original plots from the synthetic fixture.
