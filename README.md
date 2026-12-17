# When Can a Closed-Form Loss Replace Sampled Universum Noise? Moment Propagation through ReLU Networks

**Takushige Katsura, Tokyo City University.** Manuscript under review, 2026. Releases up to v1.1.0 spell the name Takusige Katura.

## Revision results

[Table 7, Tables S21–S22 and learning curves](results/revision/README.md) · [How to reproduce the results](REPRODUCE.md) · [Design and data dictionary](configs/revision/protocol.md)

The revision compares two changes to the auxiliary step on 1,000 MNIST images. The result files include both matched-update and matched-time comparisons, the fixed-weight diagnostics and the sensitivity analysis. The raw records behind them (`revision-raw.zip`, 339 MB) are attached to the [v1.2.0 release](https://github.com/katsura-tcu/universum-moment-surrogate/releases/tag/v1.2.0).

## Original study

Replacing sampled-noise training with the closed-form surrogate left MNIST test accuracy within 0.15 percentage points (pp) of sampled training in all **20** independent-pixel conditions of the plain NumPy network. In the PyTorch fully connected confirmation on MNIST, Fashion-MNIST and CIFAR-10 (18 fresh training draws), the gains over supervised training had the same sign for both methods in all **12** conditions. This repository contains the training and diagnostic code, draw and initialization seeds, final test counts, wall-clock measurements, fixed-weight numerical simulations and plot inputs behind these results. The paper-to-code index below follows the original study numbering. In the revised article, original Tables 1–4 are Tables 3–6 and Figures 1–5 are Figures 2–6. Identify appendix results by subject. The CNN position and propagation tables are A4–A5 and the observational contrasts are A6. Supplementary Sections 1–9 retain their numbers.

## Reproduce the results from the logs

From the repository root, create an environment with Python 3.12. The commands below assume a POSIX shell.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
bash checks/check_all.sh
python figures_src/render_figures_en.py
```

The manuscript tables and figures use five further commands, each described in the index below. They run from the saved logs and simulation outputs, except `noise_examples.py`, which needs the MNIST files.

```sh
python scripts/r14_tables/gain_tables.py results outputs/r14_tables
python scripts/r14_tables/extra_checks.py .
python scripts/r14_tables/make_tables.py . outputs/r14_tables
python figures_src/render_r14_figures.py figures
python figures_src/noise_examples.py --mnist-root data/MNIST/raw --output-dir figures
```

Reference copies of the table outputs are in `results/r14_tables/`. The recomputation reproduces them to about 1e-13 in the numeric columns. On values that sit exactly on a rounding tie, such as the "Output layer only" entry of Table 3 at 100 images (−2.2875), floating-point differences between NumPy builds can flip the last printed digit. The manuscript prints −2.287.

The seven checks take approximately 10–20 seconds on a recent desktop CPU. They run offline without datasets or weights. The renderer writes four English PNG/PDF pairs to `figures/`. Allow roughly 10–30 seconds and enough memory for a 600-dpi raster. The manuscript figures used **Noto Sans CJK JP**. Install that font for the original layout. Matplotlib can use its bundled font, or you can set `UNIVERSUM_FONT` to an installed family.

The verified environment used Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.1.1, Matplotlib 3.11.2, threadpoolctl 3.8.0, PyTorch 2.12.0 and torchvision 0.27.0. For the original PyTorch arithmetic, use the CUDA 13.0 builds of the pinned pair on an NVIDIA GPU supporting TF32 and CUDA graphs. The original device was a GeForce RTX 5090. With a compatible driver, the following installs those builds before the remaining dependencies.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.12.0 torchvision==0.27.0
python -m pip install -r requirements.txt
```

## Paper-to-code index

Paths in the input column are relative to `results/` unless they start with `numerical_simulation/`. The commands print recalculated values. Accuracy differences are in percentage points (pp). Times are for analysis or rendering from the saved data. The training study names in the last column are arguments to `python scripts/replay.py`. The checks in `checks/` keep the entry names of the earlier manuscript version in their printed output (for example `confirm`, `t4`, `a2`). The index below tells which of them back each item of the revised manuscript.

| Paper item | Inputs | Reproduce | Training or measurement |
|---|---|---|---|
| Algorithm 1, Tables A1–A3 | Literature and mathematical correspondences. The numerical implementations are in `src/univ_formula.py`, `src/univ_dense.py` and `src/univ_out.py`. | `python checks/moments.py` (about 1 s, values, gradients and singular cases) | `formula`, `stage4` |
| Section 3.5 and Supplementary Section 6, computation times | `timing/wallclock_results.json`, including individual repetition totals | `python checks/timing.py` (<1 s) | `python scripts/measure_wallclock.py`, Linux CPU affinity and optional CUDA, allow 15 min |
| Section 4, draw design, baselines and Supplementary Section 1 | `mnist/regbase/results.csv`, `bridge/main/validation_grid.csv`, `bridge/formula_more/{historical_individuals,seeds,precision_plan}.csv`, `configs/` at repository root | `python checks/setup.py` (1–3 s). The other checks validate the pairing within each comparison. | `selection`, `grid` |
| Figure 1, MNIST digits and samples from five fitted Gaussian laws | The official MNIST IDX files, draw 7 with 1,000 images | `python figures_src/noise_examples.py --mnist-root data/MNIST/raw` (seconds). Prints a hash of each row. | none |
| Table 1 and Section 5.1, independent-pixel gains and surrogate-minus-sampled gaps in 20 conditions | `mnist/univ_formula/individuals.csv` (20 draws, two initializations) | `python scripts/r14_tables/gain_tables.py results outputs/r14_tables`, then `make_tables.py`. Reference copy: `results/r14_tables/gain_gap_table.csv` and `manuscript_tables_rows.tex`. `python checks/equivalence.py --values` (2–6 s), entries starting with `t4` | `formula`, `laws` |
| Table 2 and Section 5.2, cross-dataset fully connected confirmation in 12 conditions | `bridge/formula_more/new_individuals.csv` (18 draws, three initializations) | the same commands as Table 1. `python checks/discussion.py --values` (1–4 s) | `new-draws`, `bridge` |
| Table 3 and Section 5.3, retained penalty terms and updated layers | `mnist/univ_formula/{individuals,supplement_individuals,supplement_comparisons}.csv` | `scripts/r14_tables/gain_tables.py` writes `ablation_table.csv`. `python checks/equivalence.py --values`, entries starting with `t6` or `center` | `formula`, `spread` |
| Section 5.4 and Supplementary Sections 2–3, position-only conditions and factor exchanges | `mnist/univ_cond/{individuals,comparisons,endpoint_pairs,endpoint_investigation_pairs}.csv`, `mnist/pixbase/results.csv` | `python checks/equivalence.py --values`, entries starting with `a2`. `scripts/r14_tables/extra_checks.py` prints the tuned-baseline confirmation. | `factors`, `confirmation`, `dose`, `subspace`, `projections`, `pixel-baselines`, `pixel-sweep` |
| Section 6.1 and Supplementary Section 4, correlated noise and the sampled batch size | `mnist/univ_dense/individuals.csv`, `mnist/univ_out/individuals.csv`, `mnist/univ/{results,comparisons}.csv` | `python checks/limits.py --values` (2–6 s), `D0`–`D3`, `gain`, `large`. `scripts/r14_tables/gain_tables.py` writes `law_contrasts.csv`. | `correlated` |
| Table 4, Figures 2–5 and Supplementary Section 7, fixed-weight simulations | `numerical_simulation/{analysis,exp1_toy,exp2_fc_decomp,exp3_stages,exp4_cnn,exp5_grad}` and `results/mnist/univ_out/gradient_summary.csv`, `results/bridge/cnn_next/{comparisons,layers_summary}.csv` | `python figures_src/render_r14_figures.py figures`, `OPENBLAS_NUM_THREADS=1 python numerical_simulation/check_reproduction.py`, `python checks/limits.py --values` | `stage4`, `scripts/diagnostics.py trajectory`, `logits`, `fixed`, `precision`, `leakage`, and the experiments in `numerical_simulation/` |
| Section 6.4, Tables A5–A6 and Supplementary Sections 5 and 7, CNN position and propagation | `bridge/cnn_next/{individuals,comparisons,leakage,fixed_weights,layers,precision_layers}.csv` | `python checks/limits.py --values`, `position`, `contamination`, `ratio`, `retrain` | `cnn`, `scripts/diagnostics.py leakage`, `fixed`, `precision` |
| Table A7 and Section 7, observed accuracy comparisons | `mnist/univ/{results,comparisons}.csv`, `mnist/univ_formula/supplement_individuals.csv`, `bridge/{main,pix,formula}/results.csv`, `bridge/univ/{linear,data_stats,comparisons}.csv` | `python checks/discussion.py --values`; `scripts/r14_tables/extra_checks.py` | `laws`, `spread`, `architecture`, `pixel-bridge`, `linear`, `input-stats` |
| Supplementary Section 9, equivalence assessments and adjusted tests | the logs listed above | `python checks/equivalence.py --values`, `python checks/limits.py --values`, `python checks/discussion.py --values` | as above |

The seven checks verify the logs and the recalculated comparisons. They do not parse the manuscript's TeX, so the correspondence between a printed table cell and a recalculated value is the one listed in this index. The figure scripts reproduce the manuscript's PDFs byte for byte in the original environments: Figures 1–4 under Matplotlib 3.11.2 and Figure 5 under Matplotlib 3.10.8. Under 3.11.2 Figure 5 differs in appearance. Figure 1 additionally needs the font named by `UNIVERSUM_FONT` (default Noto Sans CJK JP).

`python checks/figures.py` checks all four figures' plotted quantities against run-level counts and diagnostic measurements. For Figure 3 this includes 768 cell–draw points, the draw-cluster bootstrap and the pooled trajectory medians. Individual check times depend on CPU, BLAS and filesystem speed.

## Data and fresh training runs

The digit experiments use the official MNIST IDX files. The PyTorch studies also use Fashion-MNIST and CIFAR-10. Download the train and test splits through torchvision; allow several minutes for a first download. The default root is the repository's `data/` directory. To reuse data, set `UNIVERSUM_DATA` to the parent of the torchvision directories `MNIST/`, `FashionMNIST/` and `cifar-10-batches-py/`. The NumPy loader accepts compressed or extracted IDX files under `MNIST/raw/`.

```sh
python scripts/download_data.py MNIST
python checks/draws.py
python scripts/replay.py formula --where n=1000 --where panel=F2c:P --where draw=7 --where seed=1 --epochs 1
# Fetch the other two datasets for the cross-dataset studies.
python scripts/download_data.py Fashion-MNIST CIFAR-10
```

The draw check compares 100 training-set hashes and the validation split. The smoke command uses one epoch of labeled presentations, 20 supervised and 20 auxiliary updates, and evaluates all 10,000 test images. In the verified environment it returned 6,826 correct. For the paper endpoint, omit `--epochs 1` to use the full 4,000 supervised updates.

`scripts/replay.py STUDY` trains every design listed for that study. Each repeated `--where COLUMN=VALUE` narrows the selection. `--limit 1` runs the first match. The runner takes condition identifiers, settings and seeds from the logs, trains from initialization, and writes fresh counts as JSON records to standard output. It does not overwrite the released results. The `grid` study reports validation counts. The `input-stats` study recomputes the draw-level input moments for the variance-ordering prediction in Table 14. Use `--device cpu` for a CPU PyTorch run; the original CUDA and CPU arithmetic can produce different endpoints.

```sh
python scripts/replay.py correlated --where method=F3 --where kind=F --where n=1000 --limit 1
python scripts/replay.py factors --where cell=N_standardize --where arm=position --where strength=1.0 --where n=1000 --limit 1
python scripts/replay.py new-draws --where dataset=Fashion-MNIST --where n=5000 --where arm=dense-P-full --limit 1
python scripts/replay.py input-stats --where dataset=CIFAR-10 --where n=1000 --where draw=1
python scripts/replay.py cnn --where condition=P --where arm=all_pair --where n=1000 --limit 1
python scripts/diagnostics.py trajectory --n 1000 --law F --draw 7 --seed 1
python scripts/diagnostics.py logits --n 300 --law W --draw 7 --seed 1
python scripts/diagnostics.py fixed --law P --draw 1 --state noise
python scripts/diagnostics.py precision --law P --draw 1
python scripts/diagnostics.py leakage --law P --draw 1
```

The diagnostic entry points regenerate the weights they measure. A1 uses draws 7–18 and seeds 1–2 on F/W/B/P at 100 and 1,000 images, with the additional 400,000-image reference for draws 7–8 and seed 1. Its supplementary logit panel uses draws 7–8 and seeds 1–2 on F/W/B at 300 and 3,000 images. B2 fixed-weight measurements use draws 1–6 and initialization 1. The deepest-layer precision extension evaluates 8,192,000 synthetic images per draw and law. New diagnostic tables go to `outputs/diagnostics/`. New wall-clock measurements go to `outputs/timing/`.

**Training time.** The original 3,360 NumPy formula fits took about 27 minutes with 12 single-threaded workers. The dense correlated-noise training/diagnostic phase took about 46 minutes with nine workers. A2's main phase took about 40 minutes with 11 workers. The 18-draw B1 extension took about eight minutes on the original GPU. The original B2 run including diagnostics took about 83 minutes. These are historical parallel or GPU wall times. The public replay command runs designs serially. For example, the archived confirmation rows sum to about 5.3 hours of individual fits, and the A2 rows to about 9.3 hours. A single ordinary fit usually takes seconds on the original hardware; the covariance diagnostics and corrected CNN training can take substantially longer.

## Log format, seeds and inference

`configs/run_logs.csv` inventories **23 endpoint tables and 48,138 rows**, including reused arms, identity controls and replay records. A row counts once in its own table. Historical and combined analyses can refer to the same model. Use the study, dataset, model, training size, arm or panel, draw, initialization seed and, where present, factor setting and auxiliary strength to identify a run.

| Encoding in the inventory | Rows | How to read the endpoint |
|---|---:|---|
| `stored_integer` | 32,216 | The source table already contained integer `correct`, `test_correct` or the matched pair `current_correct` / `historical_correct`. |
| `from_integer_errors` | 14,770 | The source logged integer `errors`. The release also supplies `test_correct = 10000 - errors`. |
| `from_accuracy_lattice` | 1,152 | The earlier `bridge/main` and `bridge/pix` files logged per-run accuracy fractions. Each fraction times 10,000 was within 1e-8 of a unique integer. The release keeps `acc` and adds `test_correct` and `test_count`. |

Every test endpoint in the inventory has denominator 10,000. `accuracy_pct` is a percentage, whereas `acc` is a fraction. Early-stopping columns are secondary endpoints. The 144 PyTorch validation-grid fits were evaluated only on the 5,000-image validation split. Eight nonfinite fits have empty validation counts. Fixed-weight diagnostics and timing repetitions measure losses, gradients, moments or elapsed time. Neither the validation grid nor those measurements supplies test endpoints.

`configs/training_draws.csv` gives the actual draw seeds and the nested 100-image seeds. Validation uses seed 1730. The NumPy draw seed is `1729 + 100*(draw-1)`; the nested 100-image subsample uses that seed plus two. PyTorch uses class-balanced draws at the same draw seed. NumPy supervised ordering uses initialization seed plus 40. The PyTorch order and noise seeds are `31000 + 100*draw + seed` and `41000 + 100*draw + seed`. B1's 54 draw–initialization combinations and all three streams are enumerated in `results/bridge/formula_more/seeds.csv`. A2 selects split, sampling and order rules independently. `src/univ_cond.py` implements the rules saved in `results/mnist/univ_cond/registered_conditions.csv`. The Stage 4 Sobol seed is 29112026 and the rank-bootstrap seed is 41129.

The checks pair integer endpoints by draw and initialization, average seeds **within** each draw, then compute the two-sided 95% Student interval across draw means. An extra correct prediction contributes 0.01 pp. Equivalence requires both unrounded interval endpoints strictly inside ±0.2 pp. Directional decisions in the registered sign-flip families also use Holm adjustment. For the four G confirmation tests in Table 4, the check recomputes their exact sign-flip probabilities from the counts and uses the archived probabilities of the other tests in each original family for the adjustment. Published rounded cells are checked at their display precision. Replays and the decomposition identity are checked as integers.

## Fixed-weight numerical simulations

The five experiments cover synthetic ReLU networks, MNIST endpoint losses and training trajectories, CIFAR-10 layerwise errors, and MNIST gradients. Each experiment includes its settings, Monte Carlo seeds, estimates, standard errors and figures. The manuscript figures can be rendered directly from the CSVs on CPU. [Simulation index and results](numerical_simulation/README.md)

```sh
python numerical_simulation/paper/figures_src/render_numsim_figures.py
python numerical_simulation/fetch_inputs.py
python scripts/download_data.py MNIST
OPENBLAS_NUM_THREADS=1 python numerical_simulation/check_reproduction.py
```

The fetch command uses the authenticated GitHub CLI to retrieve `fixed-weight-inputs-v1.1.0.tar.gz` from tag `v1.1.0`. It verifies the archive and each of its 99 files before installing them under `outputs/fixed-weight-inputs/`. For an offline installation, pass `--archive PATH` and set `UNIVERSUM_DATA` to an existing data directory containing `MNIST/raw/`. The final command uses CUDA and prints the replayed and archived estimates side by side.

## License and citation

The code and accompanying release files use the MIT License. The datasets are distributed by their respective providers. See [LICENSE](LICENSE).

**Suggested citation.** Katsura, Takushige (2026). *When Can a Closed-Form Loss Replace Sampled Universum Noise? Moment Propagation through ReLU Networks*. Manuscript under review, Tokyo City University. Accompanying code, seeds and run logs. [Repository](https://github.com/katsura-tcu/universum-moment-surrogate) · [Machine-readable citation](CITATION.cff)
