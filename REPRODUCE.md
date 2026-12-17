# Reproducing the revision experiments

This guide covers the additional MNIST study and the numerical checks. The original study uses the repository README. A command marked **untested** was not run for this package test. Times are from one Linux workstation and include startup unless specified. The observed smoke test and numerical checks used a pre-existing Python environment. A clean installation and the full training sequence with these portable files remain **untested**.

## 1. Get the code

```sh
git clone --branch v1.2.0 https://github.com/katsura-tcu/universum-moment-surrogate.git
cd universum-moment-surrogate
```

Tag v1.2.0 consists of base snapshot `bca124516e671e8ad9fb5b1fdfa4aae703c281dd` plus the revision code, checks and results. The earlier tag v1.1.0 lacks the later scripts. See `configs/revision/source_versions.csv` for the experimental and portable script digests. Run the commands from the repository root in a single shell. Choose a new work directory and set the data location as appropriate. The environment in Section 2 must be available before the Python commands.

```sh
export REPRO="$PWD" ADD="$PWD"
export WORK="$(mktemp -d)"
export UNIVERSUM_DATA="$REPRO/data"
cp -R "$ADD/scripts/revision" "$WORK/"
cp -R "$ADD/checks/revision/verification" "$WORK/"
export X="$WORK/revision/experiments"
export V="$WORK/verification"
export C="$ADD/results/revision/experiments"
export OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="$WORK/mpl" TMPDIR="$WORK"
```

From the directory containing this guide, check the additions with `sha256sum --quiet -c SHA256SUMS`. The scripts write next to themselves in the work copies. Keep the archived results read-only. Do not run Python with `-O`.

## 2. Prepare Python

Reference system and measured versions are in `configs/revision/environment.txt`. Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2 and threadpoolctl 3.8.0 were used here. Full runs require Linux CPU affinity, the time zone database and one BLAS/OpenMP thread per worker. This revision trains on CPU. The freeze includes the GPU packages used by the broader repository.

For an existing environment set `PY=/absolute/path/to/bin/python`. For a new one, prepare matching wheels in `WHEELHOUSE`. The installation below is **untested**, with duration unknown.

```sh
python3.12 -m venv "$WORK/venv"
export PY="$WORK/venv/bin/python"
"$PY" -m pip install --no-index --find-links "$WHEELHOUSE" -r "$ADD/configs/revision/requirements-frozen.txt"
```

## 3. Supply the data

Place the four original gzipped train/test image/label files under `$UNIVERSUM_DATA/MNIST/raw`. Preserve the compressed bytes. See `scripts/revision/trial/sources.sha256` for four data, five module and two other input hashes. There `REPO/` denotes the base repository and `DATA/` the data directory. The original README covers acquisition, which is **untested** here. The local checks below require no network.

```sh
"$PY" -B "$REPRO/checks/draws.py"
```

Checked in 2.06 s. Expect 100 matching image sets and the validation split. The primary study uses 1,000 training images, 5,000 validation images and 10,000 test images. The archived key list is `$C/design_20261215.csv`.

## 4. Run the five endpoints

```sh
"$PY" -B "$ADD/scripts/revision/smoke.py" "$REPRO" > "$WORK/smoke.jsonl"
```

Checked with the identical wrapper, 20.655 s. Each fit uses MNIST draw 7, initialization 1 and 4,000 supervised steps. The base runner is `scripts/replay.py formula`. No epoch override is used. The expected numbers correct are 8,934 for SUP, 8,988 and 8,924 for MC50 under P and F, then 8,988 and 8,872 for CF under P and F. Check for five matches. If counts differ, inspect hashes, dtype and thread settings before proceeding. Different machines may give different endpoints.

## 5. Check saved results and formulas

```sh
env PYTHON="$PY" bash "$REPRO/checks/check_all.sh"
"$PY" -B "$ADD/checks/revision/original_counts.py"
"$PY" -B "$ADD/checks/revision/endpoints.py"
"$PY" -B -W error "$V/equations.py"
"$PY" -B -W error "$V/gradients.py"
"$PY" -B -W error "$V/s16.py"
"$PY" -B -W error "$V/summary.py"
```

Checked, exit 0 in each case. Times in order were 8.86, 0.47, 0.32, 0.68, 2.28, 0.56 and 0.48 s. The original count check reads 15,630 selected integer records and matches 99 rows in `results/revision/original_conditions.csv`. It prints the ablation and S10 estimates. Expect 20/20 independent-pixel equivalences, with 2/12, 4/12 and 6/12 in the fully connected pilot, confirmation and combined sets. The compact endpoint check reads archived CSVs, including 200 distinct historical test counts. It reconstructs 13 accuracy intervals, 13 gains and six paired contrasts per design. Average paired integer differences over the two initializations within each draw, convert to percentage points and form a 95% Student interval across 20 draws. For fixed updates the P contrast CF minus MC50 is −0.142 pp [−0.175590, −0.108410]. The F contrast is −0.484 pp [−0.644961, −0.323039]. Only the former interval lies strictly within ±0.2 pp. HC, RQMC, PCA and time-limited comparisons are exploratory.

Expect 21 rows in `$V/verification_summary.csv`. Compare with `results/revision/verification/`. Matrix and marginal integral errors were at most 1.11×10⁻¹⁶ and 2.22×10⁻¹⁶ respectively, to display precision. All 32 CF/MC50 blocks passed. One of the 160 perturbations crossed a ReLU kink. The earlier S16 check recalculates block standard errors and verifies nine displayed cells against the numeric excerpt. Three other small-sample CNN comparisons exceeded the historical criterion. See `s16_records.csv` and `configs/revision/verification_criteria.md`. Line references in the archived prose check refer to the original typeset source and can differ in the excerpt. The HC check is separate.

**Optional archived records.** The file `revision-raw.zip`, attached to the [v1.2.0 release](https://github.com/katsura-tcu/universum-moment-surrogate/releases/tag/v1.2.0), contains the exact 1,352 JSON and 272 NPZ files named in `results/revision/large_files.csv`. Set `ARCHIVE` to their parent, containing `main/runs`, `main/weights`, `budget/runs`, `diag/runs`, `diag/vectors` and `diag_budget/runs`. Its SHA-256 digest is `079da0473174fd4afc0a27915e0c25e927f2e31ff14011b0cc4649941c5ad5c9`.

```sh
unzip revision-raw.zip -d "$WORK"
export ARCHIVE="$WORK/revision-raw"
env REVISION_RAW="$ARCHIVE" "$PY" -B "$ADD/checks/revision/verify_d3.py"
```

Checked on the local records in 1.31 s. Expect 1,624 verified asset digests, 15 tables, 185 rows and 1,403 displayed values. This checks the archived numerical report, the base repository inputs and saved records. The portable manifests keep original fingerprints but normalize paths. They cannot resume a run. Original script digests, portable script digests and data inputs can be checked separately. Only the original records can pass the original archive hashes.

## 6. Plan and run the full revision

These four design listings were checked in about 0.5 s each. They do not train models.

```sh
"$PY" -B "$X/run_main.py" --full --dry-run
"$PY" -B "$X/run_diag.py" --full --dry-run
"$PY" -B "$X/run_budget.py" --full --dry-run
"$PY" -B "$X/run_diag.py" --full --budget --dry-run
```

Expected sizes are 480 fits with 96 snapshot files, 176 diagnostic points, 520 serial fits and 176 points with time windows. For P and F, draw 7–26 and initialization 1–2, use the same labeled order with batch size 50 and learning rate 0.08. SUP is shared under fixed updates and trained separately under each time limit. At fixed updates, each other method performs one auxiliary step per supervised step. The diagnostic draws are 9, 12, 13 and 16. Each reference uses one million samples in 1,000 blocks. See `configs/revision/protocol.md`.

**Fresh computation is untested.** Start with the untouched script copies from step 1. Keep `REVISION_RAW` unset. Run the following commands in order and stop on any failure. Use a dedicated host for the serial timings. The first command checks existing midpoint arrays or trains the two needed CF trajectories up to update 2,000. Reading existing arrays was tested in 0.47 s. Generating absent arrays is **untested**. The recorded HC checks passed 82/82 directions.

```sh
"$PY" -B "$X/prepare_trial.py"
"$PY" -B "$X/check_grad.py"
"$PY" -B "$X/check_values.py"
"$PY" -B "$X/run_timing.py" --measure
"$PY" -B "$X/run_main.py" --full --workers 16
"$PY" -B "$X/summarize.py" --full
"$PY" -B "$X/run_diag.py" --full --workers 16
"$PY" -B "$X/diag_tables.py" --full
"$PY" -B "$X/d3_time.py"
"$PY" -B "$X/run_diag.py" --full --budget
"$PY" -B "$X/diag_tables.py" --full --budget
"$PY" -B "$X/run_budget.py" --full
"$PY" -B "$X/summarize.py" --full --budget
```

Look under `$X/{main,diag,diag_budget,budget}` for manifests, runs and CSVs. Stay in the same work copy for a resume. It checks source and data hashes. After a failure inspect the corresponding `failures/` and check the inputs. Never pool incomplete runs. The historic main run took 654.379 s with 16 workers. Diagnostics spanned approximately 353 s, then 533 s for their time windows. Time-limited training ran in two parts, 130 then 390 fits. The second part took 1,109.868 s. The historical training budgets were 2.134719361 s and 3.359799978 s per fit for P and F. A new calibration is machine dependent. Do not substitute the separate cost measurements from `d3_timing.json` for `timing_v2.json`.

## 7. Regenerate the tables and plots

Use a separate script copy for saved data. Plotting needs only `main/curves.csv` as its numerical input. The full numerical report also requires the optional archive in step 5.

```sh
mkdir -p "$WORK/saved"
cp -R "$ADD/scripts/revision" "$WORK/saved/"
export Y="$WORK/saved/revision/experiments"
cp -R "$C/main" "$C/budget" "$C/diag" "$C/diag_budget" "$C/d3_timing.json" "$Y/"
"$PY" -B "$Y/d3_figures.py"
env REVISION_RAW="$ARCHIVE" "$PY" -B "$Y/d3_report.py"
"$PY" -B "$ADD/checks/revision/endpoints.py" "$Y"
```

Checked with archived data. Plot generation took about 1.24 s and produced `rev1_figA_curves` and `rev1_figB_auxloss` as PDF and PNG. The 15 table bodies in `$Y/d3_results.md` matched the archived report in `$C`. The report and endpoint check took 0.65 and 0.32 s. After fresh computation, the corresponding commands are **untested**.

```sh
"$PY" -B "$X/d3_figures.py"
"$PY" -B "$X/d3_report.py"
"$PY" -B "$ADD/checks/revision/endpoints.py" "$X"
```

For the original study the base README gives commands for the older tables, plots, fixed weights and CUDA checks. The original table labels `tab:equivalence-mnist`, `tab:equivalence-bridge` and `tab:mechanism` retain their meaning when numbering changes.

