# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A benchmark of early-stopping inference for random forests. A full forest queries every
tree; the methods here stop voting once the result is (statistically) settled. The
benchmark measures cost (trees queried, time) and how often the early answer agrees with
the full forest. Methods: IB pruning, HYPER, GLEE, MARGIN (+ own variants `margin_pi`,
`margin_wc`), OWN (the project's own method), and regression variants (`glee_reg`,
`own_reg`). Retired methods (`IBRegression`, formerly `ib_reg`) live in
`src/quick_inference/archive.py`: not registered, not exported. The overview is in `README.md`. The full documentation, in
Polish, is the Obsidian vault in `docs/`: start at `docs/Start.md`, and see
`docs/Architektura.md` for the data flow.

## Commands

Python 3.12+ is required (the pinned numpy/scipy don't support 3.11). Only the methods are
an installable library: `quick_inference` (`src/quick_inference/`, flat, with the IB tables
as package data; depends on numpy, scipy, scikit-learn), installed editable with
`pip install -e .` (included in `requirements-dev.txt`). `benchmark/`, `data_generate/` and
`analysis/` are top-level packages that are never installed: run them with `python -m`
from the repo root (no `sys.path` edits anywhere). Setup on Windows: `setup_windows.bat` (creates `.venv`, installs
`requirements-dev.txt`, generates synthetic data and downloads the UCI datasets).

```sh
# tests (from the repo root; pyproject.toml puts src on the path and turns RuntimeWarning into an error)
python -m pytest
python -m pytest tests/test_glee.py
python -m pytest tests/test_glee.py::test_name
python -m pytest -k glee
python -m pytest --cov            # coverage of src/quick_inference only (.coveragerc)

# benchmark (from the repo root); config paths resolve against cwd, then the repo root
python -m benchmark                                     # uses config.toml
python -m benchmark configs/check/binary.toml           # quick check
python -m benchmark configs/agreement/binary/all.toml --resume  # skip methods already in out_file

# analysis: run from the repo root
python -m analysis.summary        # metrics + agree_full >= pi check
python -m analysis.report         # statistical report from data/results/agreement/*.parquet
python -m analysis2.binary_analysis          # independent binary analysis -> CSVs in data/results/analysis2/binary/
python -m analysis2.binary_analysis.view     # notebook (# %% cells) that displays those CSVs
python -m analysis2.multiclass_analysis      # same for multiclass (+ .view); input file set in its data.py
python -m analysis2.regression_analysis      # same for regression (+ .view)

# hyperparameter tuning (Optuna TPE, 501 trees, 3-fold CV) -> data/results/tuning/<task>.csv (+ .db)
python -m tuning configs/tuning/binary.toml

# data
python -m data_generate.generate
python -m data_generate.download
```

There is no linter or build step. `requirements.txt` holds the runtime packages and
`requirements-dev.txt` adds plotting, notebook and test tools. Never regenerate them with
`pip freeze` (in PowerShell that writes a UTF-16 file with the whole environment).

## Architecture

The layers are strictly separated:

- **`quick_inference`**: how to predict. Doesn't know about config or result
  files. Each method subclasses `ClassificationMethod` or `RegressionMethod` (`base.py`,
  both under `InferenceMethod`): `fit(rf, X_train, y_train, X_val, y_val)`,
  `predict_batch(X) -> (y_pred, n_used)`, `predict_one(x) -> (y, n_used)`, and for
  classification `predict_votes_batch/one` and `predict_proba_batch/one` (the vote
  distribution of the queried trees; its argmax must equal the hard prediction, or the
  benchmark raises an error). A subclass implements only the hooks: `_votes_batch/_votes_one`
  (votes, n_used) for classification, `_mean_batch/_mean_one` for regression. Shortcuts: `SequentialPruning` (only implement `_stop_batch(votes)`; the shared batch
  loop iterates trees over a shrinking set of active samples) and `FixedVoting` (set
  `self.voters` in `fit`). New methods are registered in `METHOD_TYPES` in `registry.py`;
  a `[[methods]]` block in the TOML maps to constructor kwargs (`build_method`). The
  library imports nothing from `benchmark/`.
- **`benchmark`**: how to measure. The measuring part (`measure.py`, `storage.py`,
  `data.py`, `modes.py`) doesn't know about the config or metrics.
  `ForestMethods` (in `measure.py`) fits methods to one forest and `run()` returns a
  stateless `ModeResult`; `measure_forest` runs the `batch`/`online` scenarios (`modes.py`)
  and returns the result rows without run columns. `run.run_metadata` builds the whole run
  identity once, before training (used by `--resume` and appended to the rows);
  `run.plan_forests` alone decides which forests a split gets and which methods each runs.
  `storage.py` imports nothing from `measure.py` and owns everything about the results
  file: the column groups and order (`COLUMNS`), the format version (`qi_format` in the Parquet metadata;
  writing into a file of another format raises), `BenchmarkSuite` (part files in
  `<out_file>.parts/`, merged once in `save()`), `store_runs` (a streaming merge: identity
  columns only, then rows rewritten run by run, one Parquet row group per run), and the
  readers `read_results` (reads any format and maps old column names), `iter_runs` (one run
  at a time) and `read_identity` (no array columns). Analysis computes metrics run by run
  (`evaluation.load_metrics`, `summary.main`), so file size doesn't bound memory; keep it
  that way, since a 5-seed agreement file is ~17 GB in pandas.
  `benchmark/methods.py` holds the config-dependent part of method building
  (`build_methods`, `rf_sklearn` via `sklearn_soft_voting`, `methods_for_forest`).
  `benchmark/__init__.py` re-exports nothing: import from the module
  (`from benchmark.storage import iter_runs`), so `benchmark.paths` and the storage readers
  stay light.
- **`analysis/`** (repo root, not installed; a package with absolute imports,
  `from analysis.metrics import ...`): computes all metrics from the results file,
  so a new metric also covers old runs. `stat_tests.py` holds every statistical test;
  `report.py` and `binary.py` call it.
- **`analysis2/`** (repo root, not installed): an independent re-analysis that imports
  nothing from `analysis/` (only `benchmark.storage` readers and `benchmark.paths`); code is
  written for readability over speed. `analysis2/binary_analysis/` reads the binary agreement
  file forest by forest into counts (cached in `<out>/cache/`) and writes only CSVs in
  readable units (`[%]`, `[pp]` in column names); `view.py` displays them.
  `multiclass_analysis/` and `regression_analysis/` hold only the task's methods and per-forest
  metrics (results file, tree count and method list at the top of their `data.py`); tests,
  tables, cache, CSV output and plots are shared in `analysis2/common/` through `Setup`.
  Docs: `docs/kod/analysis2/`.
- **`tuning/`** (repo root, not installed): Bayesian search of random forest hyperparameters
  per dataset (Optuna TPE, `max_depth`/`min_samples_leaf`/`max_features`/`max_samples`/
  `class_weight`, objective F1 of class 1 / macro-F1 / R² by inner CV). Report only: it
  never changes configs or the benchmark's forests. Own TOML format (`configs/tuning/`,
  `[tuning]`), trials stored in SQLite next to the CSV so an interrupted run resumes; the
  study records its settings and refuses to resume with others (no `--resume` flag; the
  task follows from `metric`). Imports only `benchmark.data`, `benchmark.paths`,
  `benchmark.config.config_path` and `quick_inference.params` / `.types`. Doc: `docs/kod/tuning/tuning.md`.
- **`benchmark/config.py`**: `load_config(path) -> Config` (frozen dataclass, lower-case
  fields like `cfg.folds`) reads and validates a TOML file; nothing happens at import time.
  Only `benchmark/run.py` uses it. `run.py` (`python -m benchmark`) is the
  loop: dataset → seed → fold → forest(s) → fresh method instances → benchmark → save
  (`BenchmarkRun.run_dataset` → `run_forest`, with a `Split` per (seed, fold) and a
  `TrainData` per forest). It builds the methods once up front just to fail
  fast on config errors, and skips a method with a warning when `fit` fails (e.g. a
  missing IB threshold table for 4+ classes) instead of aborting.
- **`benchmark/paths.py`**: all data directories, as absolute paths from the repo root.
- **`data_generate`**: `generate.py` (synthetic) and `download.py` (UCI); both
  take `seed` from `config.toml` (`config_seed()`).

Things that aren't obvious from a single file:

- **Trees vote by class index, not label.** `self.trees` is a list of `FastTree` (not
  sklearn estimators); `tree.predict` returns indices `0..l-1`, and the label is
  `self.classes[idx]`. The test fixtures deliberately use non-`0..l-1` labels (strings,
  gapped ints) to catch index/label mix-ups.
- `FastTree` exists because sklearn's per-call validation dominated single-sample timing.
  The forest trains with `n_jobs=-1`, then predicts single-threaded (`n_jobs=None`) for
  fair timing.
- Calibration (HYPER, OWN, MARGIN*) uses out-of-bag data or a validation set
  (`calib = "val"`, needs `val_size > 0`), both in `calib_data.py` (`calibration_votes` /
  `calibration_set` pick the source; the out-of-bag path reads the private sklearn
  attributes `rf._get_estimators_indices()` and `rf._n_samples`). Results shared
  by the methods of one forest are computed once through `memo.forest_memo` and are
  read-only (writing to them raises `ValueError`).
- IB threshold tables are precomputed `.npz` files in `src/quick_inference/tables/` (`T{trees}_L{classes}_pi{pi}`).
  The table/recursion size grows like `C(T+l, l)`, so at `T=501` only `l <= 3` is
  feasible; `multiclass = k` (leader plus the k-1 strongest rivals) works around this.
  The `.npz` key `prog` is a deliberate Polish leftover.
- Run identity: a `(dataset, seed, fold)` run is fully reproducible from the seed. Rows
  with the same settings, scenario and method replace stored rows; `config`, `git_rev`,
  `finished_at`, `test_idx` and `y_proba` are not part of the identity. `--resume` relies on this.
- Use an odd number of trees for binary tasks (ties: `full_voting` picks the lower index,
  IB/HYPER count a tie as a leader loss).
- Tests cover only the `quick_inference` library (`benchmark/`, `analysis/`, `tuning/`,
  `data_generate/` and the configs are not tested). Every expected value must come from a
  source independent of the code under test (sklearn public API, a formula from the paper
  computed with scipy, brute force, a hand-worked case, the docs, or a method's guarantee
  with a 3-sigma margin); never snapshot a method's own output. Small forests (`T = 51`,
  for which `T51_L2_pi95.npz` / `T51_L3_pi95.npz` ship in the package); add an even `T`
  where ties matter. A new method gets the shared input/output checks by adding a factory
  to `tests/test_contract.py`. Rules and the per-test references: `docs/Testy.md`.

## Conventions

- **Language:** code identifiers and everything the code prints are in English; comments,
  docstrings and `docs/` are in Polish. `CHANGELOG.md`, commit messages and PR text are in
  English. Commits use the `feat:` / `fix:` / `refactor:` / `test:` / `docs:` / `perf:` /
  `chore:` prefixes.
- **Docs are updated together with the code.** A change normally touches the matching
  module note in `docs/kod/<package>/<module>.md`, the method note in `docs/metody/`, and
  `docs/Testy.md` / `docs/Konfiguracja.md` / `docs/Formaty danych.md` when relevant, plus a
  `CHANGELOG.md` entry; decision rationale goes in `docs/Decyzje projektowe.md`. Docs use
  Obsidian `[[wikilinks]]`. To add a method, follow `docs/Dodawanie metody.md` (class →
  registry → config → docs).
- Configs have two targets, each with `binary/`, `multiclass/`, `regression/`:
  `configs/agreement/<task>/all.toml` (agreement, trees and quality: all datasets, 5 × 5
  stratified CV, every method variant one factor at a time plus a pi sweep (regression: a small full
  grid of `pi` x `delta_std` x `t_oob`), `n_repeats = 1`,
  batch only, the full forest as the test control) and `configs/time/` (timing; `binary/real.toml`,
  `regression/all.toml`, multiclass still empty). Quick checks are in `configs/check/<task>.toml`. A new method option gets a block in
  the agreement configs (with `name` if the option isn't in the default name). Forest
  settings (`n_trees`, `max_depth`, `class_weight`) accept a list = one forest per value on
  the same split (`Config.forest_variants`); analysis tests between datasets use only the
  default variant.
  Datasets and results (`data/generated/`, `data/real_data/`, `data/results/`) are not
  tracked by git.
