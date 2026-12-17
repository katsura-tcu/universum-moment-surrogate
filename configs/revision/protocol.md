# Revision design and data dictionary

This is a distribution summary of the recorded protocol. For the original data split see `configs/mnist/draw_hashes.json` in the base repository. All paths below refer to `results/revision/experiments/` unless indicated.

## Training and pairing

Normalize MNIST pixels to [0,1]. Use a 784 → 96 ReLU → 10 network, supervised minibatches of 50 and SGD at 0.08 with no momentum, decay, dropout or smoothing. The fixed-length comparison uses 4,000 supervised updates. All methods except SUP make one subsequent auxiliary update of unit weight at the same learning rate. Fit both Gaussian laws inside each stratified training draw. P uses separate pixel means and variances. F uses the centered training data matrix divided by the square root of the training size as a factor. Gaussian samples are not clipped.

The historical comparison is CF versus MC50. HC replaces the first-order off-diagonal hidden covariance with a bivariate calculation while keeping the second-order output approximation. MC50 and MC64 draw independent normal samples. RQMC64 scrambles a 30-bit Sobol rule anew per update and uses 64 points. Inverse-normal input is clipped to [2⁻³¹, 1−2⁻³¹]. MC64 and RQMC64 share a factor. Descending principal components are an additional sensitivity analysis under F only. Random streams, dtype and the distinction between archived and audit environments are in `configs/revision/environment.txt`. Input identifiers in `design_20261215.csv` use sorted training image IDs. Run hashes for training IDs retain their original order.

Fixed updates have 480 unique fits. The two panel views of the same SUP fit in `main/individuals.csv` produce 520 rows. `main/old_check.csv` compares 200 distinct integers. Report accuracy as a percent and paired differences as percentage points. Use 20 draw means in each interval. No decisions on equivalence were registered for the additional exploratory contrasts.

## Timing

`timing_v2.json` is the calibration used by the recorded time-limited runs. Count setup after loading the data, then the time for complete supervised and applicable auxiliary updates. Exclude the unsuccessful next step, weight backups, scoring and saving. `budget/costs.csv` distinguishes accepted and backup-inclusive times. SUP runs separately for each law. The starting method rotates across paired draws and initializations. No result from a missing run is imputed. The 520 fits were interrupted at a draw boundary after 130 completed fits and continued with the original design. A separate low-priority typesetting process on a different CPU may have overlapped with 13 fits during the resumed session. No fits were excluded or retried on this basis. Shared-resource effects are unknown.

`d3_timing.json` supplies the separate cost measurements after 20 warm-up steps, five blocks of 200. Its new calibration measurements did not set the recorded training limits. The historical logical CPU was 4. Portable code uses that CPU when present in the eligible core list, otherwise the first eligible one.

## Curves and fixed-weight errors

`main/curves.csv` contains 44 evaluation steps at 0, 1, 10, 50 and 100 through 4,000 by 100. Validation accuracy is a fraction in the CSV. Auxiliary objective at the gradient point has 43 applicable observations. A separate common evaluation uses 1,000 fresh samples. Structural blanks are retained. The figures use the original unsmoothed points.

For the 176 fixed-weight cases use both MC50 and CF trajectories, counting the shared initial state once. Evaluate 0, 400, 1,000, 2,000, 3,000 and 4,000 updates. Each case uses a one-million-sample reference in 1,000 blocks. `diag/diagnostics.csv` has 880 rows. Count one CF and HC evaluation and 200 repeats per sampled estimator. Compute errors within each repeat, then average within each weight set and across weight sets at each step. `diag_budget/diagnostics.csv` has 528 rows and uses five windows per sampled estimator with the same references. The recorded P and F windows were 114.652742 and 285.038020 ms. Repeated samples are not additional training draws.

## Finding the results

The [results index](../../results/revision/README.md) links the article and supplementary displays to their CSV inputs. See [implementation details](moments.md) for the derivative, factorization and endpoint conventions.

`results/revision/endpoint_hashes.csv` contains final array digests for 480 + 520 fits. A digest does not provide the parameters. `results/revision/large_files.csv` lists the external file paths and digests for the archived verifier. The fixed-weight inputs in the base repository's earlier release have their own manifest.

In the archived tables, `not recorded` marks a value absent from the available record and `not saved` an array that was not written to disk. Labels were translated into English for this release. The numerical fields are unchanged.
