# Methods and data conventions

[Overview](README.md) · [Running a study](WORKFLOWS.md)

## 1. Loading and fields

A case is one periodic microstructure with one orientation assignment and one prescribed monotonic loading history. A geometry can appear with several texture assignments, all of which share one partition and fold. The field networks are queried at a load coordinate. They do not feed the last predicted field into the next step.

The retained solver increments are 0 to 128 in steps of 4, then 144 to 640 in steps of 16. This gives 65 evaluation rows. Training draws from 33 rows, every other retained state in each region. Row numbers and solver increments have different meanings. The scalar input is $u=i/640$ for solver increment $i$. Networks use $u$, $u^2$ and $u^3$.

| Channels | Meaning | Encoding |
| --- | --- | --- |
| 0–8 | First Piola–Kirchhoff stress $P$ | Divide Pa by $10^8$. Multiply the encoded values by 100 for MPa. |
| 9–17 | Deformation gradient $F$ | $100(F-I)$ |
| 18–26 | Plastic deformation gradient $F_p$ | $100(F_p-F_{p,0})$ |
| 27–38 | Twelve slip resistances | Subtract the initial value and divide Pa by $10^6$ |

Flatten each $3\times3$ tensor row by row. In particular, the nine stress components are retained independently. P9 is not a six-component Voigt vector or a scalar equivalent stress. The decoder predicts the first 18 channels only. The other 21 provide additional supervision to the grain model.

## 2. Initial microstructure

The supported pairs $(G,n)$ are $(10,12)$, $(20,16)$ and $(30,18)$, where $n^3$ is the prediction grid. Solver input generation repeats each coarse voxel twice on every axis, keeping the original boundaries. The importer places the native fields in spatial order, encodes each state and averages each $2\times2\times2$ block in float64 before casting to float32. All voxel averages are taken on the reference grid.

The orientation array contains one unit quaternion per grain, scalar first. The synthetic generator uses random unit quaternions for the random class. For the other classes it draws a random axis and an angle uniform over a cap, 45° around C100 for weak texture and 15° around C100, C110 or C111 for the stronger textures. The centre rotation maps the sample loading axis to the selected crystal direction in the passive convention. A cap uniform in angle is not uniform in orientation-space volume.

| Feature block | Components |
| --- | --- |
| Grain orientation, 39 | Quaternion (4), rotation matrix (9), sorted absolute axial Schmid factors for 12 FCC systems under the two rotation conventions (24), two fourth-power direction sums (2) |
| Grain morphology, 7 | Volume fraction, three positive-axis interface counts per grain voxel, three mean-square offsets about a periodic centre |
| Cubic stiffness, 21 | Upper triangle in the order 11, 22, 33, 23, 13, 12, divided by $10^{11}$ Pa |
| Static voxel features, 12 | Quaternion, three relative coordinates, distance to the nearest outside voxel, three normalised distance-gradient components, volume fraction |

The material defaults for rotated stiffness are $C_{11}=106.75$, $C_{12}=60.41$ and $C_{44}=28.34$ GPa. The elastic tensor is rotated before the 21 coefficients are extracted. The default import path uses a DAMASK orientation. The dependency-light example uses a SciPy crystal-to-sample rotation. Keep coordinate, quaternion, slip and modulus conventions aligned with your material template. Sorted Schmid features do not label the twelve resistance channels, whose order follows the solver.

## 3. Grain-to-voxel coupling

The encoder acts on 12 static channels and 21 broadcast stiffness components. Two 128-channel GELU transformations with periodic channel shifts are followed by a 16-channel projection. Within-grain pooling gives one spatial embedding per grain. This is concatenated with the 46 grain descriptors, 21 elastic coefficients and 3 load coordinates. The grain head uses two residual blocks of width 80 and separate macroscopic and grain-specific readouts. The adjacency input in this model is the identity. Its spatial context comes from the voxel encoder and volume pooling.

Let $v_g$ denote a grain volume fraction and let $m$ and $a_g$ denote the two readouts. Before the zero-load subtraction, the grain state has the form

$$
q_g=m+a_g-\sum_h v_h a_h .
$$

The prediction is the scaled difference of the loaded and unloaded outputs. The grain loss in normalised coordinates is a channel-weighted mean-square error of the volume-weighted macroscopic state plus 1.5 times the channel-weighted mean-square error of grain deviations. Deviations are averaged equally over grains. Channel weights are 5 for axial stress, 1.5 for eight remaining stresses, 1 for the deformation gradient and 0.6 for the last 21 targets.

The 18 predicted grain channels are broadcast to their voxels and concatenated with the 33 static channels. The decoder uses width 24 and three periodic depthwise filters with dilations 1, 2 and 3. Each is followed by pointwise mixing. Let $B$ broadcast grain values and $A$ take arithmetic voxel means within grains. For a static input $s$ and the raw decoder $d$, omitting affine scales for clarity,

$$
r=d(B\hat q,s)-d(0,s),\qquad
\hat y=B\hat q+(I-BA)r .
$$

Since $AB=I$, $A\hat y=\hat q$ channel by channel. This conserves the predicted grain means. It does not establish stress equilibrium or guarantee correct grain means. The uniform control changes the dynamic input to $d$ to its cell average and keeps the original coarse reconstruction. The training target for the correction is $y-BAy$, computed from the reference field. The decoder never receives a true grain mean as a deployment input.

## 4. Comparisons and optimisation

| Argument | Model | Trainable parameters per network |
| --- | --- | ---: |
| `grain` | Grain predictor including the initial encoder | 67,550 |
| `H` or `uniform` | Frozen grain predictor plus separately optimised residual decoder | 5,514 in the decoder |
| `CNN` | Periodic direct 3D CNN | 47,351 |
| `CNN39` | Same CNN plus a training-only 13-to-21 head | 47,624 during fitting |
| `FNO` | Four Fourier layers of width 16 retaining $[-4,4]^3$ | 751,170 |
| `UNet` | Two-pool periodic U-Net with widths 12, 24 and 48 | 225,330 |

Direct models receive 79 initial voxel channels and the three load coordinates. They subtract an unloaded forward pass. CNN39 adds the grain objective with coefficient one. Its first 18 grain outputs are averages of the predicted field. The additional head estimates the remaining 21 from pooled hidden activations. The U-Net requires a side length divisible by four and cannot run on the 18³ grid. Its inclusion in this code does not imply identical study cohorts for all baselines.

The field objective is pointwise MSE plus 0.15 times MSE of periodic forward differences averaged over three axes. H and uniform optimise normalised within-grain residuals. Direct models optimise the normalised total field. Adam uses gradient-norm clipping at one. Scratch grain training uses a cosine decay from 0.001 towards 0.0002 over the grain budget. The decoder and direct models decay over the first 18,000 steps, then hold the lower rate. The decoder uses the same bounds as the grain model. Direct models use 0.0003 and 0.00006. Fine-tuning restarts Adam and decays from 0.00002 towards 0.000002 over the new budget.

Sampling balances the five texture groups and allocates homogeneous-grid batches in proportion to available cases within each group. Each field model is assessed at initialisation, one third, two thirds and the end. The earliest minimum of the equally weighted five-group validation P9 MSE determines the checkpoint.

## 5. What the errors measure

For pointwise stress error $e$, define $M$ as the cell average broadcast to every voxel. Under equal reference-volume weights,

$$
\langle e^2\rangle=\langle (Me)^2\rangle+\langle (BAe-Me)^2\rangle+\langle (e-BAe)^2\rangle .
$$

These terms quantify the error in the cell mean, between-grain contrasts and within-grain fluctuations. The first two sum to the grain error. Each stress MSE is averaged over nine components and reported in MPa². The default trajectory mean gives all 65 retained rows equal weight. Strain-weighted and terminal alternatives are explicit options in [analysis.py](scripts/analysis.py).

For the local fluctuation, let $T$ denote the reference mean square, $a$ the predicted-to-reference RMS ratio and $\rho$ the normalised inner product. The local MSE equals $T(1-\rho^2)+T(a-\rho)^2$. These two contributions quantify alignment and amplitude. Zero-energy cases have no defined alignment. Terminal upper-tail overlap is computed for both total axial stress and its within-grain fluctuation. Ties at the top 5% threshold receive fractional membership.

[compare.py](scripts/compare.py) pairs the same cases and training seeds, then averages MSE across seeds before taking ratios. A positive reduction means lower MSE for the candidate. The bootstrap resamples complete geometry blocks within strata defined by grain count and the set of observed textures. The resulting interval describes geometry sampling variation conditional on the supplied fits. A stratum with one geometry provides no internal resampling variation.
