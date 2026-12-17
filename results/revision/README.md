# Additional MNIST results

In this paired comparison, P denotes independent Gaussian pixels and F denotes full covariance. The plain 784–96–10 network uses 1,000 training images. We average the two initializations for each of 20 training draws before constructing two-sided 95% t intervals. Each test set has 10,000 images.

## Article Table 7

Test accuracy differences in percentage points. The first column of estimates fixes the supervised step count. The second limits training to the measured time needed to set up and complete 4,000 MC50 steps, about 2.135 s for P and 3.360 s for F on a single CPU thread. Methods finish different numbers of updates.

| Law | Contrast | 4,000 steps | Equal time |
|---|---|---:|---:|
| P | CF − MC50 | -0.1420 [-0.1756, -0.1084] | -0.1345 [-0.1643, -0.1047] |
| P | HC − CF | +0.0645 [+0.0471, +0.0819] | -0.2458 [-0.2995, -0.1920] |
| P | RQMC64 − MC64 | +0.0035 [-0.0239, +0.0309] | -3.5810 [-3.7746, -3.3874] |
| F | CF − MC50 | -0.4840 [-0.6450, -0.3230] | +0.4602 [+0.2967, +0.6238] |
| F | HC − CF | +0.4300 [+0.3049, +0.5551] | +0.4360 [+0.3498, +0.5222] |
| F | RQMC64 − MC64 | +0.0090 [-0.0881, +0.1061] | -2.2712 [-2.4091, -2.1334] |

MC50 and MC64 use independent Gaussian samples. CF uses the closed-form surrogate. HC changes its off-diagonal hidden covariance calculation. RQMC64 scrambles a 64-point Sobol net for each update. Only the original CF minus MC50 comparison at 4,000 steps was assessed for equivalence. The additional comparisons are exploratory.

| Evidence | Fixed steps | Fixed time |
|---|---|---|
| Per-run test counts | [Runs](experiments/main/individuals.csv) | [Runs](experiments/budget/individuals.csv) |
| Test accuracy | [Means and intervals](experiments/main/accuracy.csv) | [Means and intervals](experiments/budget/accuracy.csv) |
| Gains over supervised training | [Gains](experiments/main/gains.csv) | [Gains](experiments/budget/gains.csv) |
| Paired differences | [Contrasts](experiments/main/contrasts.csv) | [Contrasts](experiments/budget/contrasts.csv) |
| Timing | [Update costs](experiments/main/costs.csv) | [Step counts and elapsed times](experiments/budget/costs.csv) |

The [additional HC minus MC50 contrast](experiments/main/supplement.csv) was outside the comparison plan. RQMC64-PCA under F is a sensitivity check. The fixed-step data include 480 fits, with the same supervised-only fits listed under both laws. The time-limited data include 520 fits.

## Supplementary Table S21 and Figures S6–S7

- [Loss and gradient errors by step](experiments/diag/by_step.csv) and [by training trajectory](experiments/diag/by_trajectory_step.csv). Filter step to 4000 for Table S21 and use the absolute and relative columns. The timing column uses aux_median_ms in the update costs above.
- [Errors under equal estimation time](experiments/diag_budget/by_step.csv). The fixed weights and reference inputs are shared across methods at each point.
- [Validation and auxiliary losses](experiments/main/curves.csv). The recorded auxiliary objective precedes the auxiliary update. The common diagnostic follows the complete update. See the [plots](curves) and [plotting script](../../scripts/revision/experiments/d3_figures.py).

## Supplementary Table S22

[Formula and gradient checks](verification/verification_summary.csv) · [HC checks](experiments/check_grad.json) · [Historical test counts](experiments/main/old_check.csv) · [Archived estimates for Table S16](verification/s16_records.csv)

See the [data dictionary](../../configs/revision/protocol.md), [implementation notes](../../configs/revision/moments.md) and [reproduction guide](../../REPRODUCE.md). The [15 archived tables](experiments/d3_results.md) contain the extended numerical results. The [optional archive manifest](large_files.csv) gives relative paths, sizes and SHA-256 digests. The individual test counts, sampled trajectories and summary CSVs can be inspected without the raw archive.
