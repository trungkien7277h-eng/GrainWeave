# Figure reconstruction

These scripts expect separately supplied aggregate tables and plot inputs. No measured or simulated values, figure files or weights are included. The training and synthetic examples run independently of this directory.

Set `GRAINWEAVE_SOURCE` to the directory containing the numbered CSV tables and its `plotted` subdirectory. Set `GRAINWEAVE_OUTPUT` to a writable output directory. Defaults are `source-data` and `redrawn` at the repository root. Install Matplotlib before rendering.

From the repository root, use `python figures/redraw.py` for the main plates. The additional entry points `grain_plate.py`, `fourier_plate.py`, `effect_plot.py` and `locations.py` cover conditioning, Fourier baselines and localisation. The four `verify_*.py` programs check arithmetic across the associated tables. The schemas, axes and panel layouts follow the original study design.

For a comparison from your own runs, see [the main guide](../README.md).
