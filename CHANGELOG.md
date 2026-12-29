# Changes: config for extra binary variants, OWN shown as MIX in plots (2026-12-28)

- **New `configs/agreement/binary/extra.toml`**: `MARGINWC_k1_norm`, `MARGINWC_k0_norm`,
  `MARGINWC_k-1_norm` and `OWN_lam0.9_pi98`, added to the runs of `binary/all.toml` (same `out_file` and settings,
  `skip_existing = true`). About 5.5 h, mostly forest training. Run on
  2026-12-29; the four variants are in the savings vs agreement plots, not in `data.METHODS`.
- `analysis2.binary_analysis.tradeoff` labels OWN as MIX, its name in the thesis. Code, method
  names and result files keep `OWN`.
- Docs: `docs/Konfiguracja.md`, `docs/kod/analysis2/binary_analysis.md`.

# Changes: savings vs agreement plots (2026-12-28)

- **New `python -m analysis2.binary_analysis.tradeoff`**: plots the mean share of saved trees
  against the mean agreement with the full forest (from the counts cache), separately for the
  per-sample methods and for the MARGIN family, as PDF and PNG in the new `data/plots/`
  (`benchmark.paths.PLOTS_DIR`). The MARGIN plot also shows variants outside `data.METHODS`
  (`MARGINPI_pi98`, `MARGINWC_pi98` and the `_norank` ones); tables and tests are unchanged.
- Docs: `docs/kod/analysis2/binary_analysis.md`, `docs/kod/benchmark/paths.md`, README.md, CLAUDE.md.

# Changes: SOFTMAX in the binary analysis (2026-12-23)

- **`SOFTMAX_pi98` added to `analysis2/binary_analysis`** (`METHODS`, new family `SOFTMAX`), so
  the analysis covers 13 variants. Friedman, ranks / CD and Holm corrections now run over 13
  variants and differ from earlier outputs. The counts cache does not need `--rebuild`.
- **`configs/time/binary/{real,bagging,mlp}.toml`**: a `SOFTMAX_pi98` block (17 blocks), because
  T6 requires every analysed method in the timing file.
- Docs: `docs/kod/analysis2/binary_analysis.md`, `docs/Decyzje projektowe.md`,
  `docs/Konfiguracja.md`, `configs/time/README.md`.

# Changes: regression agreement config with 51-tree forests (2026-12-18)

- **New `configs/agreement/regression/t51.toml`**: a copy of
  `configs/agreement/regression/all.toml` (same datasets, 5 x 5 CV, 17 method blocks, depth 5)
  with 51 trees per forest instead of 501, written to
  `data/results/agreement/regression_t51.parquet`. One seed took 25 min, so the full run is
  about 2 h, mostly forest training.
- `analysis2/regression_analysis/data.py` now reads that file: `TREES = 51`, 8 variants at
  `pi = 0.95` (GLEEREG and OWNREG with `t_oob` 5 / 20 / 50, `delta_std` 0.05 / 0.1).
# Changes: MLP bagging in its own configs (2026-12-17)

- **`bagging_mlp16` moved out of the bagging configs** into
  `configs/agreement/{binary,multiclass}/mlp.toml` and `configs/time/binary/mlp.toml`; the
  `bagging.toml` files keep `bagging_lr` and `bagging_linsvc`. The settings and method blocks
  are the same in both files, so the linear ensembles (seconds to train) can run apart from
  the networks (most of a day per agreement task). The agreement MLP configs write into the
  same `out_file` as `all.toml` and `bagging.toml` (no parallel runs); the timing MLP config
  writes `data/results/time/binary_mlp.parquet`. Run identity is unchanged, so rows are the
  same as from the former combined configs.
- Docs: `docs/Konfiguracja.md`, `configs/time/README.md`, `docs/Decyzje projektowe.md`,
  CLAUDE.md, `analysis2/binary_analysis/view.py` glossary.

# Changes: early stopping for MLP bagging members (2026-12-17)

- **`bagging_mlp*` members train with `early_stopping=True`** (`benchmark.data.base_estimator`;
  stratified 10% of each member's sample held out, stop after 10 epochs without improvement).
  A 501-member MLP16 ensemble trained in 65 s / 77 s instead of 355 s / 321 s (phishing /
  magic, 16 cores). Cost: the full ensemble is less accurate (phishing 96.8 → 94.3%, magic
  87.7 → 86.9%); agreement with the full ensemble and members queried barely change.
  `lbfgs` cannot be combined with it (sklearn applies early stopping to `adam` / `sgd` only).
- **Run identity unchanged** (the model is still `bagging_mlp16`): no `bagging_mlp*` results
  existed except `configs/check/bagging.toml`, whose MLP rows now differ from a rerun.
- Config headers (`configs/agreement/*/bagging.toml`, `configs/time/binary/bagging.toml`) give
  the new cost: on the order of a day per agreement task, 1.5–3 h for the timing config.
- Docs: `docs/kod/benchmark/data.md`, `docs/Decyzje projektowe.md` (measured alternatives),
  `docs/Konfiguracja.md`.

# Changes: timing config for bagging ensembles (2026-12-17)

- **New `configs/time/binary/bagging.toml`**: the protocol, datasets (11 real binary) and 16
  method blocks of `configs/time/binary/real.toml`, on bagging of logistic regression,
  LinearSVC and MLP16 (501 members, `bag_max_features = 0.7`), without `rf_sklearn`.
  Results in `data/results/time/binary_bagging.parquet`. A separate file because the random
  forest has `max_depth = 5`; `speedup_vs_full` compares the models across files, absolute
  times only when `real.toml` and `bagging.toml` run in one session (back to back).
- Docs: `configs/time/README.md`, `docs/Konfiguracja.md`.

# Changes: bagging in the agreement configs, regression_t51 check config (2026-12-17)

- **New `configs/agreement/{binary,multiclass}/bagging.toml`**: bagging of logistic
  regression, linear SVM and an MLP (`model = ["bagging_lr", "bagging_linsvc",
  "bagging_mlp16"]`, 501 members, `bag_max_features = 0.7`, `max_depth = "none"`) on the same
  datasets, seeds and folds as `all.toml`, written to the same `out_file`, so `analysis2`
  sees them as extra forest-variant cells. `val_size = 0` (out-of-bag calibration only), no
  `rf_sklearn` and no soft-voting variants (bagging supports hard voting only), no per-dataset
  `class_weight` (`MLPClassifier` has none). 23 method blocks: the variants `analysis2` reads
  plus the basic variants of the other families at `pi` 0.95 / 0.98; multiclass uses
  `_top2` for IB / HYPER / OWN. Must not run in parallel with `all.toml` (same results file).
  Checked on `binary_small` / `multi_small` (1 seed, 2 folds): all 23 methods fit on every
  ensemble.
- **`configs/check/regression_t51.toml` fixed** to match its header: `reg_small` (was every
  regression dataset), 51 trees (was 201), `folds = 0` with `test_size = 0.3`; the `t_min = 10`
  block is named `OWNREG_toob5_pi95_ds0.05_tmin10` (`t_min` is not in the default name, so it
  needs one), and the per-block name comments match the parameters.
- Docs: `docs/Konfiguracja.md` (both configs), `docs/Decyzje projektowe.md` (why a separate
  config writing into the same file, `val_size = 0`, the reduced method set),
  `analysis2/binary_analysis/view.py` glossary (cells now include bagging), CLAUDE.md.

# Changes: multiclass configs with a chosen set of five methods (2026-12-17)

- **`configs/agreement/multiclass/all.toml` rewritten.** 25 method blocks instead of 79: IB
  (`multiclass` 2 / 3 / 4), HYPER (`multiclass = 2`), OWN (`multiclass = 2`, `lam` 0.25 / 0.5 /
  0.75) and GLEE for `pi` 0.95 / 0.98, MARGIN and MARGIN_WC (`rule = "normal"`) for `k` -1 / 0 /

# Changes: class weights for bagging members (2026-12-17)

- **`class_weight = "balanced"` with `model = "bagging_lr"` / `"bagging_linsvc"`** (was a
  config error). The weight goes to the base model (`base_estimator(model, seed,
  class_weight)`), not to `BaggingClassifier`, which has none. The pipeline declares no
  `sample_weight`, so each member is fitted on the rows of its bootstrap sample and weights
  classes by their counts there: the equivalent of a forest's `"balanced_subsample"`
  (checked: every member matches `clone(member)` refitted on
  `X[estimators_samples_][:, estimators_features_]`).
- **Still config errors**, reported per forest variant by `_check_ensembles` through
  `base_estimator`: `"balanced_subsample"` with bagging (same model as `"balanced"`, two
  names would give two run identities) and any weight with `bagging_mlp*` (`MLPClassifier`
  has no `class_weight`). New constant `benchmark.data.BAGGING_CLASS_WEIGHTS`.
- **No format change.** `class_weight` is an existing run column; earlier bagging rows hold
  null there, so their identity is unchanged.
- `configs/check/bagging.toml`: on `imbalanced`, `bagging_lr` and `bagging_linsvc` with
  `class_weight = ["none", "balanced"]` (`bagging_mlp16` runs only on `binary_small`).
- Docs: `docs/Konfiguracja.md`, `docs/kod/benchmark/{data,config}.md`,
  `docs/Decyzje projektowe.md` (with a trial on 51 members: balanced accuracy up, macro-F1 and
  accuracy down, more members queried), `docs/Formaty danych.md`, `config.toml`, CLAUDE.md.

# Changes: bagging of linear models and MLPs as ensembles (library, hard voting) (2026-12-17)

- **New member wrapper `FastNet`** (`src/quick_inference/trees.py`, exported): a member of a
  `BaggingClassifier` of `LogisticRegression`, `LinearSVC` or `MLPClassifier`, alone or in
  `Pipeline(StandardScaler, model)`. The scaler is folded into the first layer, the first
  layer is expanded to all ensemble features (`estimators_features_`, summed for repeated
  features), and the member's `classes_` map its outputs to ensemble class indices (a member
  whose bootstrap missed a class knows fewer classes). Hidden activations `relu`, `tanh`,
  `logistic` (`scipy.special.expit`), `identity`; forward pass in float64. Only `predict`,
  so bagging supports hard voting only.
- **`fast_trees(rf)`** returns `FastNet` members for a `BaggingClassifier` (`_fast_trees`
  became `_cached(rf, build)`); `Forest` includes `BaggingClassifier`. All hard-voting
  methods (IB, HYPER, OWN, MARGIN*, GLEE, SOFTMAX, `full_voting`) run unchanged.
- **Out-of-bag indices for bagging** (`calib_data._oob_positions`): `rf.estimators_samples_`,
  because `BaggingClassifier._get_estimators_indices()` yields (features, samples) pairs.
- **Soft voting refuses bagging.** New `ClassificationMethod._require_trees`; `Glee` and
  `SoftmaxStop` with `voting = "soft"` and `SklearnRF` raise `ValueError` in `fit` on a
  non-tree ensemble (the benchmark skips such methods with a warning).
- **Tests.** New `tests/test_bagging.py` (every member against its sklearn `predict` on its
  columns, for LR with and without a scaler, LinearSVC, MLPs with relu / tanh / logistic,
  two classes and three classes with a rare class 0; repeated features; `FullVoting` against
  hand-counted member votes; out-of-bag votes against `estimators_samples_`; soft variants
  and unsupported members raise). Fixtures `bagging_binary` (LR) and `bagging_three` (MLP,
  12 of 51 members miss class 0) also run the IB, MarginPi and SOFTMAX contract checks.
  All 10 injected mutations are caught.
- The benchmark side is the next entry (merged together).

# Changes: bagging ensembles in the benchmark (2026-12-17)

- **New forest keys `model` and `bag_max_features`** (`[forest]` and `per_dataset`, scalar or
  list = forest variants). `model`: `"rf"` (default) or `"bagging_lr"`, `"bagging_linsvc"`,
  `"bagging_mlp<N>[x<M>...]"`: a sklearn `BaggingClassifier` of `n_trees` members, each
  `make_pipeline(StandardScaler(), base)`, with `max_features = bag_max_features` (default
  0.7). Classification only, hard voting only, `max_depth` and `class_weight` must be
  `"none"` (checked in `load_config`). `benchmark.data.base_estimator` parses the model name
  (used by the config check too); `train_forest` takes `model` and `bag_max_features`.
  `forest_variants` drops duplicate random-forest combos (`bag_max_features` is `None` there).
- **New run columns `model`, `bag_max_features`** after `class_weight`: null for a random
  forest, like missing columns in older files, so existing results keep their identity
  (`--resume` verified against a file written before this change); no format bump.
- **analysis2**: the cell is (dataset, `class_weight`, `model`, `bag_max_features`); null
  values get the default-forest labels (`rf`, `none`) and only the default forest enters
  the cross-dataset tests. Count caches without the new columns are rebuilt.
- New `configs/check/bagging.toml` (three bagging models, 51 members, hard-voting methods);
  the members are `FastNet` from the library entry above.

# Configs: regression agreement and timing (2026-12-17)

- **`configs/agreement/regression/all.toml`** is now a small full grid instead of one factor at
  a time: `pi` 0.95 / 0.98 x `delta_std` 0.05 / 0.1, and for `own_reg` also x `t_oob`
  5 / 20 / 50 (4 `glee_reg` + 12 `own_reg` variants, was 27). The variants of calibration, tree
  order, `fpc`, `t_min`, `n_calib`, `n_prior` and `delta_std` 0.02 / 0.2 are gone. Datasets,
  5 x 5 cross-validation and the forest (501 trees, depth 5) are unchanged.
- **New `configs/time/regression/all.toml`**: timing of the same methods on the same 16 datasets
  and forests, 1 seed x 5 folds, `batch` and `online` (`n_online = 500`), `n_repeats = 5`,
  results in `data/results/time/regression.parquet`.

# Changes: remove `analysis/` and `tuning/` (2026-12-17)

- **Removed `analysis/`** (summary, report, binary analysis, metrics, statistical tests,
  trade-off curves, guarantee check) and its notes in `docs/kod/analysis/`. Nothing imported
  it; `analysis2/` is now the only analysis. Lost with it: average precision, MAE / MSE,
  McNemar per dataset, TOST, Wilcoxon over all pairs, `--target` calibration and the console
  summary of any results file (`docs/Wymagania.md` statuses updated).
- **Removed `tuning/`**, `configs/tuning/` and `docs/kod/tuning/`; `optuna` and `seaborn`
  (used only by these packages) dropped from `requirements-dev.txt`.
- `benchmark.paths.REPORT_DIR` removed (only `analysis/` used it); `python -m benchmark` no
  longer prints the `analysis.summary` hint.
- Comments in `config.toml` and `configs/{agreement,check}/` point to `analysis2` or to the
  `benchmark.storage` readers; docs (README, CLAUDE.md, `docs/`) updated, dead wikilinks
  replaced.

# Changes: `softmax` with soft voting (`voting = "soft"`) (2026-12-17)

- **New option `voting = "soft"`** in `SoftmaxStop` (own suggestion, name suffix `_soft`).
  The rule `sum_j exp(-beta (S_lead - S_j)) <= 1 / pi` runs on the sums of the trees'
  leaf class probabilities; the prediction is their argmax and `beta` is calibrated for
  agreement with soft voting of the whole forest (`rf.predict`), as in `GLEE_soft`.
- **Calibration data.** `calib = "oob"`: urns of out-of-bag leaves, each out-of-bag tree
  `floor(T / m)` or `ceil(T / m)` times (`urn_leaf_trajectories`), with a spread
  correction (`urn_scale`): deviations from the urn mean are scaled by
  `sqrt(m (T - 1) / ((m - 1) T))`, because a population of only `m` distinct vectors has
  `(m - 1) / m` of the trees' variance (applied on the fly in `change_points(..., scale)`:
  state `c S_k + k (1 - c) mean`, full vote unchanged); `calib = "val"`: the
  validation leaves in query order. `change_points` / `calibrate_beta` take an optional
  `table` of leaf class distributions (`None` keeps the hard path bit for bit). New
  `calib_data.oob_leaf_ids`, `val_leaf_ids`, `calibration_leaf_ids`: leaf ids `(T, n)` plus
  a table of only the reached leaves, shared through `forest_memo`.
- **Prediction** computes `exp` on the real-valued leads (`l` values per active sample per
  step); the hard variant keeps its `exp(-beta d)` table. `docs/metody/Metoda SOFTMAX.md`
  now explains where a table can and cannot replace the computation.
- **Configs.** `SOFTMAX_pi98_soft` in `configs/agreement/{binary,multiclass}/all.toml` and
  `configs/check/multiclass.toml`.
- **Tests.** Fixed-`beta` soft rule against scipy softmax of sklearn `predict_proba` sums,
  brute-force soft calibration (Dirichlet table), validation calibration, out-of-bag leaf
  ids against `rf.estimators_samples_`, urn composition, the spread correction (explicitly
  transformed vectors; urn variance equals the unbiased variance times `(T - 1) / T`);
  `softmax_soft` contract factory. All 12 injected mutations are caught.
- **Quick check** (51 trees, `imbalanced`, `hard_nonlinear`, `noisy_labels` and their
  multiclass versions, seed 1, 2 folds, `pi = 0.95`, no validation set): `SOFTMAX_pi95_soft`
  5.3 / 12.9 trees (binary / multiclass) against 7.0 / 14.6 for `SOFTMAX_pi95`, agreement
  with `rf_sklearn` 0.961 / 0.951, 4 of 12 runs below `pi` (7 without the spread
  correction); `SOFTMAX_pi95_cp_soft` 5.5 / 13.4 trees, 2 of 12. A 30-run diagnosis showed
  that even a `beta` calibrated on the test set itself leaves about half the fixed-order
  runs below `pi` (the shared first trees make test agreement vary around the point
  target); the uncorrected urn added a ~2% upward `beta` bias, which the correction removes.

# Changes: new method `softmax` (`SoftmaxStop`) (2026-12-17)

- **New classification method `softmax`** (`src/quick_inference/softmax.py`, own method).
  Stops when `softmax(beta * votes)` gives the leader at least `pi`; for two classes this
  is a fixed vote lead `ceil(logit(pi) / beta)` (the "score margin" rule of Daghero et
  al. 2021, the SPRT region compared in Schwing et al. 2011). `beta` is either given
  (`beta = 1.0`: plain softmax, an ablation) or calibrated: the largest `beta` whose
  agreement with the full forest on the calibration set is at least `pi` for it and every
  smaller `beta` (`bound = "cp"`: one-sided 95% Clopper-Pearson bound instead of the point
  estimate), just below the first threshold that fails. One pass over the calibration
  trajectories gives the agreement for every `beta`.
- **Calibration data.** `calib = "oob"` (default) draws full-length trajectories without
  replacement from urns of the out-of-bag votes scaled to `T` (as the HYPER prior):
  truncated out-of-bag trajectories (about 37% of the forest) overstated the agreement
  (0.922 instead of 0.95 on a 3-class test forest). `calib = "val"` uses the validation
  predictions in the query order (`order`).
- **Parameters.** `pi` (default 0.99, in (0.5, 1)), `beta`, `calib`, `n_calib`, `bound`,
  `order`, `seed`. Default names `SOFTMAX_pi{pi}` + `_b{beta}`, `_val`, `_cp`, order suffix.
- **Library.** `TreeOrder` stores `tree_ids` (the forest index of each tree in query order);
  new `calib_data.val_predictions` (validation tree predictions without labels;
  `val_votes` uses it with `votes_from_predictions`); `hyper._nonempty_votes` moved to
  `calib_data.nonempty_votes` (shared with `softmax`; its error message no longer says
  "prior").
- **Cost.** Prediction reads a table `exp(-beta * d)`, d = 0..T, instead of calling `exp`
  (online stop check about 3x cheaper). Calibration streams the curve (only the events
  that change the agreement are kept: about 11 MB instead of about 600 MB at 20000
  samples and 501 trees, 0.9 / 1.9 / 5.1 s for 2 / 3 / 7 classes) and is shared through
  `forest_memo` by variants that differ only in `bound` (or `order` with `calib = "oob"`).
- **Configs.** Six `softmax` blocks in `configs/agreement/{binary,multiclass}/all.toml`
  (`pi` 0.95 / 0.98, `_b1`, `_val`, `_cp`, `_rand`); `SOFTMAX_pi98` in
  `configs/check/{binary,multiclass}.toml`.
- **Tests.** `tests/test_softmax.py` (hand-worked lead, scipy softmax, `brentq` roots,
  binomial definition of the CP bound, brute-force calibration); `softmax` in the contract
  and registry tests.
- **Quick check** (51 trees, `imbalanced`, `hard_nonlinear`, `noisy_labels` and their
  multiclass versions, seed 1, 2 folds, `pi = 0.95`, batch): `SOFTMAX_pi95` 7.6 trees and
  `agree_full` 0.972 (binary; `IB_pi95` 8.9 / 0.979, `HYPER_pi95` 7.4 / 0.974), 16.7 trees
  and 0.960 (multiclass), no run below `pi`; `SOFTMAX_pi95_b1` falls to 0.887 on
  `multi_hard_nonlinear`. Docs: `docs/metody/Metoda SOFTMAX.md`, `docs/kod/methods/softmax.md`.
# Changes: multiclass and regression analysis in `analysis2` (2026-12-16)

- **New `analysis2/multiclass_analysis/` and `analysis2/regression_analysis/`**
  (`python -m analysis2.<name>`, notebook `.view`): the tables and tests of
  `binary_analysis` for the other two tasks, written to `data/results/analysis2/<task>/`.
  Multiclass adds macro-F1 and the multiclass MCC. Regression uses R2 and RMSE, agreement =
  share of samples within the method's own `delta` of the full forest, and `dev` (RMSE to the
  full forest / standard deviation of the target) in the tests.
- **New `analysis2/common/`**: statistics, tables, count cache, timing and CSV output moved out
  of `binary_analysis`, parametrised by `Setup`; `pipeline.py` and `plots.py` serve the two
  new analyses. The binary CSV files are byte-identical before and after the move.
- **Input files.** The settings at the top of each `data.py` describe the test files
  `data/results/report/{multiclass,regression}_t201.parquet` (1 seed x 2 folds, `pi = 0.95`).
  Only forests with `TREES` trees are analysed, so the 51-tree forests in those files are
  skipped. A missing dataset file leaves only the number of features empty.

# Changes: `own_reg` is GLEE with an out-of-bag starting spread (2026-12-14)

- **`own_reg` (`OwnRegression`) rewritten.** It is now `glee_reg` (subclass of
  `GleeRegression`: normal multiplier with the finite-population correction, worst-case
  calibration replaced by the mean over training samples) whose output spread starts from
  training data instead of zero: `sigmaoob_2` = median of the out-of-bag output variances of
  `n_prior` training samples, and a test sample starts as if it already had `t_oob` outputs
  with that variance, `sigma_t^2 = (t_oob * sigmaoob_2 + S_t) / (t_oob + t - 1)`. The
  inverse chi-square prior is gone: no `fit_variance_prior`, no empirical Bayes, no Student
  quantile, no `nu0 = "auto"`.
- **Parameters.** `nu0` is replaced by `t_oob` (a number >= 0, default 5); new `fpc`
  (default `true`, as in `glee_reg`); `t_min` now defaults to 15 for every `pi` (was 2;
  the agreement config has a `_tmin2` variant instead of `_tmin10`). Default names are
  `OWNREG_toob{t_oob}_...` (was `OWNREG_nu{nu0}_...` / `OWNREG_nuEB_...`), so old results
  keep their old names and the regression agreement config has to be rerun for `own_reg`.
  `t_oob = 0` is exactly `glee_reg` with the same `t_min` (with `t_min = 2` the
  calibration usually gives `pi_adj = 1`, the full forest).
- **Renames in the shared regression code.** `SequentialRegression.nu0` / `.sigma0_2` and the
  `sum_sq_threshold` arguments are now `t_oob` / `sigmaoob_2`; `own_level` takes `t_oob`,
  `sigmaoob_2`. `student_multiplier` lost its `nu0` argument (only the archived
  `IBRegression` uses it).
- **Configs.** `configs/agreement/regression/all.toml`: all `own_reg` blocks renamed to
  `OWNREG_toob5_*`; the `nu0 = 0 / 5 / 20` sweep is now `t_oob = 20 / 100` (the default 5 is
  the base variant). `config.toml` and `configs/check/regression.toml` updated.
- **Tests.** `test_rule_by_definition[student]` uses the archived `IBRegression`;
  `test_own_reg_prior_and_rule` checks the median and the GLEE rule with the starting spread;
  `test_calibrated_guarantee` uses `OwnRegression(t_oob=0, t_min=10)`.
- **Quick check** (`reg_check`, `reg_outliers`, `reg_hard_nonlinear`, seed 1, 501 trees,
  depth 5, `pi = 0.98`, `delta_std = 0.05`, batch): `OWNREG_toob5` mean `agree_full` 0.972
  with 109 trees per sample vs `GLEEREG` 0.984 with 137; per dataset 0.960 / 0.984 / 0.973
  (the guarantee is only on average, and with `order = "fixed"` one forest varies by
  1-2 pp). `t_min = 2` and `15` give identical results there: no sample stops before 15
  trees. Docs: `docs/kod/methods/own_regression.md`, `docs/metody/Metody
  regresyjne.md`, `docs/Decyzje projektowe.md`.
# Changes: Bayesian hyperparameter tuning of the forest (2026-12-14)

- **New package `tuning/`** (`python -m tuning configs/tuning/<task>.toml`).
  For every dataset of a task (`generated/<task>` and `real_data/<task>`), Optuna's TPE
  sampler searches `max_depth` (or none), `min_samples_leaf`, `max_features` (fraction),
  `max_samples` and, for classification, `class_weight`, for a 501-tree forest. A trial is
  scored by 3-fold inner cross-validation (same folds and forest seed for all trials,
  `MedianPruner` after each fold): F1 of class 1 (binary), macro-F1 (multiclass), R²
  (regression), as sklearn scorers; the task follows from `metric` (no `task` key).
  50 trials per dataset, datasets above 50 000 rows subsampled (stratified).
  Trial 0 is the sklearn default forest (`default_score`).
- **Report only.** One CSV row per dataset (`data/results/tuning/<task>.csv`): best
  parameters, mean and std of the metric over folds, default score, trial counts, time.
  Configs and the benchmark's forests are unchanged.
- **Resumable.** Trials are stored in SQLite next to the report (`<task>.db`); a rerun
  continues an interrupted study up to `n_trials` (no `--resume` flag needed; a finished
  dataset only rebuilds its row), and refuses a study made with other settings (`seed`, `metric`, `n_trees`, `folds`, `max_rows`, `drop_columns`).
- New configs `configs/tuning/{binary,multiclass,regression}.toml`; new dependency
  `optuna==5.1.0` in `requirements-dev.txt`. Docs: `docs/kod/tuning/tuning.md`,
  `docs/Konfiguracja.md`, `docs/Formaty danych.md`, `docs/Decyzje projektowe.md`.

# Changes: analysis2 binary view narrowed to 12 variants, prediction speed (2026-12-07)

- **`analysis2/binary_analysis` compares 12 chosen variants instead of 7 families.** At
  `pi = 0.98`, tree order `fixed`, out-of-bag calibration (`data.METHODS`): `IB_pi98`,
  `HYPER_pi98`, `HYPER_pi98_bal`, `OWN_lam{0.25,0.5,0.75}_pi98`, `GLEE_pi98`,
  `MARGIN_k{-1,0,1,2}`, `MARGINWC_k2_norm`, plus `full_voting`. Each variant is its own
  method in every table and test; the pairwise reference is `OWN_lam0.5_pi98`. Views A/B
  (leave-one-fold-out tuning, fixed budget) are gone: `C_configs`, `A_tuned_runs`,
  `T4_fixed_budget` and `T5_defaults` are no longer written (and are deleted from the
  output folder). `T2_main` is now the per-method mean over 25 runs per cell;
  `S4_sensitivity` is per method. A variant missing from the results file is an error.
- **New T6: prediction speed vs the full forest.** From the timing file
  (`data/results/time/binary_real.parquet`, `--time-results`): per forest, speedup =
  `full_voting` time / method time, then mean, median, Q1, Q3 and IQR over the 55 forests,
  for `batch` and `online`, with `rf_sklearn` as a second reference (`T6_speed.csv`,
  `T6_speed_per_dataset.csv`). `view.py` shows it as an IQR/median/mean plot on a log axis.
- **`view.py`**: table of analysed variants, colour by family and marker by variant.
  Docs: `docs/kod/analysis2/binary_analysis.md`, `docs/Decyzje projektowe.md`.

# Changes: first timing config, real binary datasets (2026-12-07)

- **New config `configs/time/binary/real.toml`.** The first config of the time target: the
  11 real binary UCI datasets, 1 seed × 5 folds, `batch` and `online` (`n_online = 500`),
  `n_repeats = 5`, `rf_sklearn` on, no validation set, forests as in the agreement target
  (501 trees, depth 5). 16 method blocks at `pi = 0.98`, all with tree order `fixed` and
  out-of-bag calibration: `full_voting`, `IB_pi98`, `HYPER_pi98`, `HYPER_pi98_bal`,
  `OWN_lam{0.25,0.5,0.75}_pi98`, `GLEE_pi98`, `MARGIN_k{-1,0,1,2}` and
  `MARGINWC_k{-1,0,1,2}_norm`. Results go to `data/results/time/binary_real.parquet`; run
  it in one session without `--resume`. Docs: `configs/time/README.md`, `docs/Badania.md`,
  `docs/Konfiguracja.md`.

# Changes: `quick_inference` structural cleanup (2026-12-06)

Behavior-preserving unless stated: for every method variant in `configs/agreement/*/all.toml`
on small forests (binary, 3- and 5-class, regression), names, `params`, predictions, `n_used`,
votes and probabilities are bit-identical to the previous code.

- **Fixes.** The missing-IB-table error told users to import `generate_table` from
  `methods.ib_pruning`, a module that no longer exists; it now says
  `from quick_inference import generate_table`. Library errors no longer mention the
  benchmark config (`benchmark.val_size > 0`); the benchmark adds that hint itself when it
  skips a `calib = "val"` method because `val_size = 0`. `generate_table` no longer prints.
- **Removed dead code.** `stop_ib` (was exported), `stop_ib_one`, `stop_pair`,
  `stop_pair_one` (use `stop_top(votes, threshold, k)`), `Hyper.expected_trees` and the
  never-overridden `Hyper._adjust_threshold` hook.
- **Module layout.** `base.py` is split: type aliases in `types.py`, parameter validation
  and name suffixes in `params.py`, `FastTree`/`FastRegTree` in `trees.py`, `forest_memo`
  in `memo.py`. `RegressionMethod` moved to `base.py`; all reference methods
  (`FullVoting`, `SklearnRF`, `FullAveraging`, `SklearnRFReg`) live in `reference.py`
  (was `voting.py`); `GleeRegression` has its own `glee_regression.py`. Top-level imports
  are unchanged; deep imports changed (e.g. `quick_inference.types.Task`,
  `quick_inference.trees.fast_trees`). Docs: new notes `types`, `params`, `trees`, `memo`,
  `reference` (was `voting`), `glee_regression`.
- **Task base classes.** `InferenceMethod` keeps only what both tasks share; methods subclass
  `ClassificationMethod` or `RegressionMethod` (both exported). A classification method
  implements only `_votes_batch` / `_votes_one` (votes and `n_used`); `predict_batch`,
  `predict_one`, `predict_votes_*` and `predict_proba_*` are written once in
  `ClassificationMethod` instead of in `FixedVoting`, `SequentialPruning` and `SklearnRF`
  each. Regression methods implement `_mean_batch` / `_mean_one`, no longer carry
  `classes = []` and `l = 0`, and no longer have `predict_votes_*` / `predict_proba_*`
  (they raised `NotImplementedError`; now `AttributeError`).
- **`fit` is a template method.** `InferenceMethod.fit` binds the forest (`_bind_forest` of
  the task class) and calls `_fit(data)` with a `FitData(X_train, y_train, X_val, y_val)`;
  subclasses override `_fit` only, instead of repeating the five-argument `fit` signature.
  `FitData.train` / `labelled_train` / `train_target` / `val` / `labelled_val` raise one
  uniformly worded `ValueError` when data is missing (`{method}: {purpose} needs {what} in
  fit(rf, X_train, y_train, X_val, y_val)`); the seven hand-written messages are gone.
  `OwnRegression` no longer needs an `isinstance` guard to compute its prior before the
  forest is bound.
- **Calibration data in one module.** `oob.py`, `validation.py` and MARGIN's calibration-set
  helpers are merged into `calib_data.py`. `calibration_votes` (HYPER, OWN) and
  `calibration_set` (MARGIN*) pick the out-of-bag or validation source from `calib`, so
  that dispatch and its missing-data errors exist once. Renamed:
  `margin.calibration_predictions` → `calib_data.oob_calibration_set`,
  `validation.val_predictions` → `calib_data.val_calibration_set`;
  `votes_from_predictions` moved from `margin.py`. Docs: `oob` and `validation` notes merged
  into `calib_data`.
- **HYPER urn strategies.** The prior shape (`multiclass`, `rivals`) is an `Urn` object
  (`FullUrn`, `TopKUrn`, `SubsetUrn` in `hyper.py`) with `prior`, `uniform`, `table`, `stop`
  and `stop_one`, replacing the `_mode` if-chains in `Hyper._fit`, `_stop_batch`, `_stop_one`
  and `Own._adjust_prior`. `subsets` and `keys` moved from `Hyper` to `SubsetUrn`
  (`method.urn.subsets`).
- **One GLEE stop rule.** `GleeRule(threshold, n_min)` in `glee.py` (`build`, `stop`,
  `stop_one`) is used by `Glee` and by `Own(glee=True)`, which re-implemented it.
  `Glee.threshold` / `Glee.n_min` are now `Glee.rule.threshold` / `.n_min`;
  `Own.glee_threshold` / `glee_n_min` became `Own.glee_rule`.
- **Name suffixes per class.** The global `NAME_SUFFIX` table in `params.py` is gone: each
  class declares the suffixes of its own options in `SUFFIXES` (`TreeOrder`: `order`, `Hyper`:
  `multiclass`, `rivals`, `smooth_mode`, `prior_balance`, `calib`, and so on), and `_suffix`
  looks a parameter up along the MRO. `CALIB_SUFFIX` (in `types.py`) is shared by HYPER/OWN
  and MARGIN*. Default names are byte-identical.
- **One early-stop batch loop.** `ActiveSet` (`base.py`) replaces the six copies of the
  active-sample loop (`SequentialPruning` fixed and random, GLEE soft voting, and
  `SequentialRegression` fixed and random): `predict(k)` returns one prediction per active
  sample for any tree order, and `drop(stop, k, *state)` records `n_used` and compacts the
  loop state. `TreeOrder._ask_trees`, `_votes_batch_random` and `_predict_batch_random` are
  gone. Predictions are bit-identical. Batch timing changes: on a 51-tree scratch run the
  fixed-order regression path is unchanged, classification batch is 9-13% faster and GLEE
  soft voting 31-44% faster (loop state is compacted on stop instead of gathered every
  step), so batch times of GLEE soft from before this change are not comparable.
- **Registry.** `method_type` looks the exact class up in one dict instead of looping over
  `METHOD_TYPES` with a `SklearnRF` special case.

# Changes: `benchmark/` structural cleanup (2026-12-06)

Behavior-preserving: on small check configs (binary with separate and shared validation
forests, forest variants, CV, multiclass, regression) the results files are identical to
the previous code in every column except timings and provenance, and `--resume` against
files written by the previous code skips every stored run.

- **Measurement.** The `Benchmark` class is replaced by `measure.measure_forest(...)`,
  which returns the result rows without run columns. `run_settings` is gone:
  `run.run_metadata` builds the whole run identity once, before training, and is used both
  by `--resume` and for the stored rows; `run_forest` raises if the trained forest's `T`
  or `l` differ from it. `ForestMethods`: required constructor arguments, no unused
  `index()`, `add_method` returns `None`, one batch and one online branch in `_predict`,
  explicit prediction dtype.
- **Forests.** `run.plan_forests` returns `{train_set: method names}` and is the only
  owner of that decision (the `split_methods` flag and `methods.TRAIN_SETS` are gone);
  `iter_splits` builds only the planned train sets.
- **Storage.** `BenchmarkSuite.add` takes a DataFrame, so `storage.py` no longer imports
  `measure.py`; part files are written by `store_runs` (`_write_parquet` is gone); the
  leftover-part merge moved from the constructor to `BenchmarkSuite.recover()`.
  `is_run_column` maps format-1 names itself (`iter_runs`, `read_identity` and
  `analysis/evaluation.py` no longer do it separately).
- **Config.** Forest keys are always tuples; `forest_variants` returns `ForestSpec`
  dataclasses instead of dicts. `task` is validated (a typo used to surface as "no methods
  selected"); `task`, `val_forest` and `class_weight` use the library's `check_choice`.
  The regression `class_weight` check runs on parsed values, so `class_weight = ["none"]`
  is no longer rejected for regression.
- **Package.** `benchmark/__init__.py` no longer re-exports names; `analysis/` imports
  from `benchmark.storage` / `benchmark.config`. `import benchmark.paths` no longer loads
  sklearn or the library.
- **Docs.** `docs/kod/benchmark/{measure,run,storage,config,methods,modes}.md`,
  `docs/Architektura.md`, `docs/Decyzje projektowe.md`, `docs/Dodawanie metody.md`,
  `docs/Start.md`, `CLAUDE.md`.

# Changes: independent binary analysis `analysis2/binary_analysis` (2026-12-05)

- **Analysis.** New top-level package `analysis2/` (not installed, imports nothing from
  `analysis/`, four modules: `data`, `stats`, `tables`, `__main__`).
  `python -m analysis2.binary_analysis` reads `data/results/agreement/binary.parquet`
  forest by forest into per-(forest, method) counts (cached) and writes only CSV files, in
  readable units (`[%]`, `[pp]`), to `data/results/analysis2/binary/`. The outputs are:
  - step 0 checks and T1 datasets;
  - View C: all 64 variants × 21 cells, with Nadeau–Bengio t CIs and BCa CIs;
  - View A: per family, the variant chosen leave-one-fold-out with max work reduction at
    agreement ≥ 0.98;
  - View B: fixed budgets;
  - Friedman with Nemenyi CD, Wilcoxon OWN vs each family with Holm, and Nadeau–Bengio
    within-dataset tests with win/tie/loss;
  - recommended variants, per-variant sensitivity, and target pi vs observed agreement.

  `analysis2/binary_analysis/view.py` is a `# %%` notebook that displays the CSVs, with
  plots that are not saved. Timing is skipped (`n_repeats = 1`).
- **Docs.** New note `docs/kod/analysis2/binary_analysis.md`; rationale in
  `docs/Decyzje projektowe.md` ("Analiza analysis2").

# Changes: retire `ib_reg` to an archive module (2026-12-05)

- **Library.** New `src/quick_inference/archive.py` for methods retired from the benchmark.
  `IBRegression` moved there from `regression.py`; it is no longer in `METHOD_TYPES` (the
  `ib_reg` type key is gone), nor exported from `quick_inference`. Import it with
  `from quick_inference.archive import IBRegression` to reproduce old `IBREG_*` results.
  Reason: after `pi_adj` calibration it is practically `glee_reg` (Student-t vs normal
  quantile only; same loop and spread), and the same rule is `own_reg` with `nu0 = 0`.
  `student_multiplier` and the `"student"` calibration stay in `regression.py` (`own_reg`
  uses them).
- **Configs.** The 11 `IBREG_*` blocks were removed from
  `configs/agreement/regression/all.toml` (39 → 28 blocks), and `ib_reg` from
  `configs/check/regression.toml` and `config.toml`.
- **Tests.** The regression contract factory is now `glee_reg`; the Student-t rule and the
  calibrated-guarantee tests use `OwnRegression(nu0=0)` (same rule; `t_min = 10` in the
  guarantee test, as the old `ib_reg` default).
- **Docs.** New note `docs/kod/methods/archive.md`; rationale in
  `docs/Decyzje projektowe.md` ("Metody wycofane").

# Changes: vote margins for the binary agreement runs (2026-12-03)

- **Config.** New `configs/agreement/binary/margins.toml`. `binary.parquet` is stored with
  `save_proba = false`, so it has no full-forest vote margins, and agreement can't be checked
  per margin bin (near-tie samples are where early stopping can flip the answer). The new
  config reruns the same splits and forests as `binary/all.toml` (`[benchmark]` and
  `[forest]` unchanged except `out_file` and `save_proba = true`) with only `full_voting`
  and `rf_sklearn`, plus `MARGIN_k0_val`, whose only job is to make the `train_no_val`
  forest exist. Results go to `data/results/agreement/binary_margins.parquet` and are joined
  to `binary.parquet` on (`dataset`, `seed`, `fold`, `class_weight`, `train_set`) and
  `test_idx`. Reproducibility was checked on all 1,050 forests: same `test_idx`, and the
  argmax of the full votes matched the stored `full_voting` `y_pred` on every sample.
- **Analysis.** New `analysis/guarantee.py` (`python -m analysis.guarantee`), written
  without the rest of `analysis/` as a cross-check of `analysis.report`. It tests
  `agree_full >= pi` per (method, dataset) at the run level with the Nadeau-Bengio corrected
  t-test, and calls the guarantee kept only if it is shown on every default-forest dataset
  (intersection-union test). It also runs a Holm-corrected search for violations, reports
  agreement among samples that stopped early, an exploratory cost comparison (Friedman +
  Wilcoxon/Holm), the soft-vs-hard voting baseline and minority-class agreement, and
  agreement by vote margin once `binary_margins.parquet` exists. CSV output goes to
  `data/results/report/guarantee/`.

# Changes: agreement and time targets, forest variants, streaming results I/O (2026-12-03)

`configs/` is split by purpose. Agreement (and trees, quality) does not depend on repeated
timing, so it gets its own configs that run every method once; timing gets its own target,
empty for now. Results files are now merged and analysed run by run, because a 5-seed
agreement file would not fit in memory. Rationale and the seed derivation:
`docs/Decyzje projektowe.md` ("Cele: zgodność i czas").

- **Configs.** New `configs/agreement/{binary,multiclass,regression}/all.toml`: all datasets
  of the task, 5 × 5 stratified CV (`seeds = [1..5]`), batch only, `n_repeats = 1`,
  `save_proba = false`, `rf_sklearn` on, `val_size = 0.1` in classification. Methods: each
  family's default at pi 0.95 and 0.98 only (MARGIN: k −1 / 0 / 1 / 2) plus every
  non-default option value one at a time at pi = 0.98: 65 / 73 / 39 blocks (+ `rf_sklearn`).
  Options not in default names get explicit names (`_np1000`, `_sm0`, `_mv5`, `_nofpc`, `_2s`,
  `_nc1000`, `_pg95`, `_tmin10`). `configs/time/{binary,multiclass,regression}/` is empty
  (README). `*_config_simple.toml` moved to `configs/check/<task>.toml` (results in
  `data/results/check/`). Removed: `*_config_main`, `*_config_ablation`, `*_config_params`
  (all their methods are in the agreement grid).
- **Forest variants (`class_weight`).** `[forest]` accepts `class_weight` (`"none"`,
  `"balanced"`, `"balanced_subsample"`; classification only), and every forest key
  (`n_trees`, `max_depth`, `class_weight`) accepts a list in `[forest]` or
  `[forest.per_dataset.<ds>]`: one forest per value on the same split and seed
  (`Config.forest_variants`), for paired comparisons. New run column `class_weight` (null =
  unweighted, so older files and `--resume` still match). The agreement configs train
  `["none", "balanced"]` on `imbalanced`, `rare_event` and `multi_rare_class`.
- **Streaming merge.** `storage.store_runs` reads only identity columns and rewrites rows
  run by run with `pyarrow.ParquetWriter`, one row group per run (also when a run's methods
  come from several sources after `--resume`); `BenchmarkSuite.save` passes part paths.
  Output equals the old pandas merge. Peak memory merging into a file of 30 / 60 runs
  (80 methods × 40 000 samples): 0.74 / 0.81 GB (a full read of the first: 5.6 GB).
  New readers `storage.iter_runs` (one run at a time) and `storage.read_identity`.
- **Streaming analysis.** `evaluation.load_metrics` computes `run_metrics` (and
  `calibrate` with `--target`) run by run; `report.py` and `summary.py` use it. Report and
  summary outputs are identical to before on the existing files, except one detail with
  `--target`: the binary positive class is the rarest over the whole test sets instead of
  the evaluation halves (differs only on near-balanced datasets).
- **Report.** Default files are `data/results/agreement/*.parquet`. With `n_repeats = 1`
  the report leaves out time metrics and tests (single measurements) and uses `trees_frac`
  as the cost in the between-dataset tests and `1 / trees_frac` in the trade-off plot.
  Forest variants get a paired table `class_weight_variants` and are left out of the tests.
  `run_metrics` passes `n_repeats` and `class_weight` through.
- `analysis/binary.py` defaults to `agreement/binary.parquet` and drops weighted forests.

# Changes: a readable benchmark package and results format 2 (2026-12-03)

The `benchmark/` modules are renamed by role, and the results file gets a fixed column layout
with a format version. **Breaking change for results files:** the benchmark refuses to
write into a file of another format (use a new `out_file`). `analysis/` still reads both
formats. Raw outputs (`y_pred`, `n_used`, `y_proba`, `test_idx`) are bit-identical to before.

- Modules: `runner.py` -> `measure.py` (`ForestMethods`, `Benchmark`); `suite.py` is merged
  into `storage.py` (format, writing and reading of the results file in one place); the
  scenarios (`Mode`, `check_modes`) move to `modes.py`, so `config.py` no longer imports the
  measuring layer; `run.Runner` -> `run.BenchmarkRun`; `ForestData` -> `TrainSet`.
- `run.py`: the forest data is a `TrainData` named tuple and a split is a `Split`
  dataclass instead of positional tuples; `run_metadata` builds the run columns in one
  place; `run_forest` takes 4 arguments instead of 9; `plan_forests` returns only the
  forests.
- Results format 2: columns in a fixed order (run identity -> method -> `time_s` -> arrays
  -> provenance, `storage.COLUMNS`); `forest_data` -> `train_set`; `date` -> `finished_at`,
  now set when the measurement ends (it used to be set before it); the `n_trees` column is
  dropped (always equal to `T`); `qi_format = 2` in the Parquet metadata.
  `storage.read_results` reads any format and maps the old names.
- Removed: `storage.parse_params` / `expand_params` and the default methods of
  `ForestMethods` (both unused), and `_warn_new_columns` (replaced by the format check).

# Changes: a slimmer test suite (2026-12-02)

The library test suite was too large to maintain, so it was reduced to the most important
tests: 18 test functions and 43 cases (from 76 and 535), about 4 s, with library coverage
down from 96% to 73% (the target was about 70%). Every kept test is unchanged and still
checks against an independent reference. Decisions are in `docs/Testy.md`.

- Kept: the stopping rule of every method against its reference (IB, HYPER table brute
  force at even `T`, OWN `lam = 0` = IB, HYPER/OWN prefix and guarantee, GLEE Wald rule,
  MARGIN `N*`, `trees_needed` brute force, IBREG/GLEEREG/OWNREG rules and the calibrated
  IBREG guarantee); FastTree and the reference methods against sklearn; the
  output/online-equals-batch contract for one method per code path (IB, MarginPi, IBREG);
  the registry and `params_json` row identity.
- Removed: `tests/test_fit_inputs.py`, parameter validation and default names, input
  formats, bad shapes, empty batches, read-only shared results, cache invalidation, and
  variant tests (`interval="exact"`, soft voting, random order, `calib="val"`, MARGIN
  rankings and worst case, the regression calibration simulation, the cell-by-cell checks
  of the shipped IB tables). The `five` fixture and `tree_probas` helper are gone.
- 9 of the 23 mutations from the earlier mutation check are no longer caught; they are
  listed in `docs/Testy.md`. The empty-batch `IndexError` with `order="random"` is still
  unfixed but no longer recorded by a strict xfail.

# Changes: a new test suite for the quick_inference library (2026-12-02)

The old `tests/` suite (164 cases, also covering the config, result storage, metrics and the
report) is replaced by a suite that tests only the installed library. Every expected value
comes from a source independent of the code under test: the scikit-learn public API (each
tree's `predict`, `rf.predict`, `rf.estimators_samples_`), closed forms from the method
papers computed with scipy, brute-force enumeration, hand-worked cases, documented names,
or the methods' statistical guarantees with a 3-sigma margin. Decisions and the per-test
reference are in `docs/Testy.md`.

- `tests/`: `conftest.py`, `test_contract.py` (one factory per method runs the shared
  input/output checks), `test_fit_inputs.py`, `test_params.py`, `test_shared.py`,
  `test_ib_pruning.py`, `test_hyper_own.py`, `test_glee.py`, `test_margin.py`,
  `test_regression.py`: 76 test functions, 535 cases, about 9 s.
- Coverage is measured on `src/quick_inference` only (`.coveragerc`): 96%.
  `pyproject.toml` puts only `src` on the pytest path.
- A mutation check (23 bugs injected one at a time) is caught in full; its first run found
  three gaps (ties at even `T`, regression calibration), now covered.
- Found bug, not fixed here: every `order="random"` method raises `IndexError` on an empty
  batch (`TreeOrder._ask_trees`); recorded as a strict xfail in `test_empty_input`.
- No longer tested by `pytest`: `benchmark/`, `analysis/` (including `metrics` and
  `tradeoff`), `data_generate/`, and the validation of every config in the repository.

# Changes: the installed library holds only the methods (2026-12-02)

The first `quick_inference` package also shipped the benchmark, the dataset scripts and
`paths.py`, which broke outside an editable install (`data/` and `config.toml` were looked
up two levels above the package, and the IB tables in `data/tablice/` were not shipped).
Now `pip install` gives only the methods; the research tooling stays in the repository and
runs from its root. Results are unchanged (the three `configs/*_config_simple.toml` runs
give identical rows, apart from `time_s`, `date`, `git_rev` and `config`). Reasons:
`docs/Decyzje projektowe.md` (section "Pakiet quick_inference").

**Layout**
- `src/quick_inference/` is the flat methods library (was `src/quick_inference/methods/`):
  `from quick_inference import Hyper`, `from quick_inference.hyper import ...`.
- The IB threshold tables moved from `data/tablice/` to `src/quick_inference/tables/` and
  are package data. `ib_pruning.TABLE_DIR` points there; `generate_table` takes an optional
  `out_dir`. `IBPruning` keeps its constructor, so stored `params` are unchanged.
- `benchmark/` (was `src/quick_inference/benchmark/`, with `paths.py`), `data_generate/`
  (was `src/quick_inference/datasets/`) and `analysis/` (now a package, absolute imports)
  are top-level directories that are not installed.
- `benchmark/methods.py`: `build_methods`, `ForestData`, `FOREST_DATA`, `REFERENCE_TYPES`,
  `uses_val` and `methods_for_forest` (was `registry.py`). The library's `registry.py`
  keeps `METHOD_TYPES`, `build_method` and `method_type`; the `rf_sklearn` check moved to
  the benchmark's `build_methods` (same message).
- `pyproject.toml`: installs only `quick_inference` plus `tables/*.npz`; dependencies are
  numpy, scipy and scikit-learn (pandas and pyarrow stay in `requirements.txt`). pytest
  `pythonpath` is `.` and `src`.

**Commands** (from the repo root)
- `python -m benchmark [CONFIG] [--resume]`, `python -m data_generate.generate`,
  `python -m data_generate.download`, `python -m analysis.summary`,
  `python -m analysis.report`, `python -m analysis.binary`.

**Docs**
- New note `docs/kod/benchmark/methods.md`; `docs/kod/paths.md` →
  `docs/kod/benchmark/paths.md`, `docs/kod/datasets/` → `docs/kod/data_generate/`; paths
  and commands updated across the vault, README and `Decyzje projektowe.md`.

# Changes: `quick_inference` package, config object, benchmark loop as functions (2026-12-02)

`src/` held flat modules: the benchmark had to be run from `src/` (`import config`), and
`analysis/`, `demo/`, the tests and the dataset scripts all added `src/` to `sys.path`.
The code is now one installable package; results are unchanged (the three
`configs/*_config_simple.toml` runs give identical rows before and after, apart from
`time_s`, `date`, `git_rev` and `config`). Reasons: `docs/Decyzje projektowe.md`
(section "Pakiet quick_inference").

**Layout**
- `src/quick_inference/`: `methods/` (was `src/methods/`), `benchmark/` (was
  `src/benchmarking/` plus `config.py` and `testing.py`), `datasets/` (was
  `src/data_generate/`), `paths.py` (was `src/data_paths.py`).
- New `pyproject.toml`: the package (`pip install -e .`, now in `requirements-dev.txt` and
  `setup_windows.bat`) and the pytest settings (replaces `pytest.ini`; `pythonpath` is
  `src` and `analysis`). `analysis/paths.py` and every `sys.path` insert are removed.
- Commands: `python -m quick_inference.benchmark [CONFIG] [--resume]` (from any
  directory; replaces `cd src; python testing.py ../configs/...`),
  `python -m quick_inference.datasets.generate`, `python -m quick_inference.datasets.download`.
- `methods/ib_pruning.py` imports `quick_inference.paths` instead of the flat `data_paths`.

**Benchmark**
- `benchmark/config.py`: `load_config(path) -> Config` (frozen dataclass, lower-case fields
  such as `cfg.folds`, `cfg.methods`) instead of module constants read at import time; the
  `QI_CONFIG` environment variable is gone. Validation is unchanged, and `modes` is now
  checked at load time. `config_seed()` reads only `seed` for the dataset scripts.
- `benchmark/run.py` (was `testing.py`): `main()` with `argparse`, `plan_forests`,
  `print_header`, `iter_splits` and a `Runner` class; output and saved rows are the same.
- `benchmark/runner.py` merges `forest_methods.py`, `benchmark.py` and `modes.py`.
  `ForestMethods.run` returns a `ModeResult(y_pred, n_used, times, proba)` and keeps no
  state (`ForestMethods.Y_pred`, `N_used`, `times`, `proba` are removed); `Benchmark` keeps
  the results in `results[mode]` and reads method details in `to_frame()`.
  `Benchmark.release()` is removed: the loop drops the forest when `run_forest` returns.

# Changes: 2×5 cross-validation, sample indices, tests against the control, UCI datasets (2026-12-02)

A review of `binary_full.parquet` (10 datasets × 10 seeds × 20 methods) showed the results
could not support strong conclusions: Wilcoxon over 171 method pairs gave 98 raw p < 0.05
and none after Holm (the smallest possible p with 10 datasets, 2/2¹⁰, is above Holm's
threshold for 171 pairs); test sets of the 10 random 70/30 splits overlapped, and McNemar
summed `b`, `c` over seeds, counting the same samples several times; `noisy_labels` and
`outliers` shared 19,600 of 20,000 rows. Reasons for every decision:
`docs/Decyzje projektowe.md` (section "Protokół badań").

**Benchmark**
- New `[benchmark] folds`: `0` keeps one train/test split per seed (`test_size`), `K >= 2`
  runs K-fold cross-validation per seed (`StratifiedKFold` in classification, `KFold` in
  regression, `shuffle=True, random_state=seed`), so every sample is tested exactly once
  per seed. `config.TEST_SIZE` is the actual test share (`1/K`), and `config.py` now
  validates `folds` and `val_size < 1 - test share` (the check moved from `testing.py`).
  `config.toml` defaults to `seeds = [1, 2]`, `folds = 5`.
- Classification splits are stratified, including the train/test split and the
  validation set, unless a class has fewer than `max(folds, 2)` samples.
- `benchmarking.data`: `can_stratify`, `make_splits` (test indices permuted with
  `default_rng([seed, fold])`, because `KFold` returns them sorted and the online mode uses
  the first `n_online`) and `val_split`.
- Results rows get `folds`, `fold`, `stratified` and `test_idx` (the dataset rows of the
  test samples, `int32`, in `y_true` order; `Benchmark(..., test_idx=)`). `test_idx` is in
  the new optional `INDEX_COLS` and not part of the run identity, so `--resume` works as
  before and old files still load (missing `fold` reads as `0`).

**Analysis and statistical tests**
- All tests live in `analysis/stat_tests.py`; `report.py` and `binary.py` call the same
  functions (`binary.py` drops its own `holm`, `tost`, `critical_difference`).
- Sample-level tests run per pass (all folds of one seed, every sample once): McNemar
  (`mcnemar_table`, Holm per method and repetition, `mcnemar_summary`: datasets rejected in
  every repetition) and the `agree >= pi` guarantee (`pi_guarantee_table`, exact one-sided
  binomial, Holm per method, Clopper–Pearson interval; regression uses agreement within
  `delta`).
- TOST per dataset uses the Nadeau–Bengio corrected variance s²(1/J + n_test/n_train);
  the TOST over datasets is unchanged. New `report.py --eq-margin` (default 0.005);
  TOST now also covers balanced accuracy.
- Main between-dataset test: Wilcoxon of every method vs the full ensemble with Holm over
  k − 1 (`wilcoxon_control_*`); all pairs stay as `wilcoxon_pairs_*.csv`. A power note is
  printed when Wilcoxon cannot reject H0 with N datasets (2/2ᴺ >= alpha / (k − 1)).
- Friedman reports the Iman–Davenport F, which makes the decision; post-hoc vs the
  control (`posthoc_control_*`, z test on mean ranks, Holm) and Nemenyi reject only after
  Friedman rejects.
- Between-dataset tests use speedup and balanced accuracy / R² vs the control;
  `agree_full` is ranked without the control (the control's value is always 1).
- `evaluation.passes`, `run_metrics` with `folds`, `fold`, `test_size`, `n_agree_delta`;
  `summary.py`, `metrics.py`, `evaluation.py` handle folds (fold-to-fold ±1 differences
  in `n_test` / `n_train` no longer split a dataset into variants).
- `report.py` without arguments reads `data/results/{binary,multiclass,regression}_main.parquet`.
- `binary.py`: run key `(dataset, seed, fold)`, default file `binary_main.parquet` (falls
  back to `binary_full.parquet`), `FILTERS` to pick one setting from a file with several
  (e.g. `forest_data`).

**Datasets** (`src/data_generate/`)
- Each synthetic dataset gets its own seed derived from `seed` and its name, so datasets
  no longer share rows and adding one does not change the others. `*_small` and `*_check`
  moved to `data/generated/sanity/` and stay out of the statistical tests.
  `data/generated/manifest.csv` records generator, parameters and seed. The script removes
  `.parquet` files it no longer generates from the task and `sanity` folders.
- `data_download_real.py` downloads about 10 UCI datasets per task, all CC BY 4.0, capped
  at 100,000 rows (stratified in classification), classes encoded as `0..l−1`, classes
  with fewer than 100 rows dropped, and writes `data/real_data/manifest.csv` with authors,
  DOI, license and changes. Full list and citations: `docs/Zbiory danych.md`.
- The downloader skips datasets already downloaded (file plus manifest row); new
  `--only a,b` and `--force`. `setup_windows.bat --force-download` passes `--force`.

**Configs**
- New `configs/*_config_main.toml` (all datasets of the task, 2×5 CV, `rf_sklearn`, one
  method per family plus the control) and `configs/*_config_ablation.toml` (the variants
  next to each family's base method, `pi` 0.95 / 0.98 / 0.99, `val_size = 0.1`). They
  replace `configs/*_config_full.toml`; old `*_full.parquet` results still load.
- `*_config_simple.toml` and `*_config_params.toml` read `generated/sanity/*_check` and
  use `folds = 0`. Results of `params` configs come from regenerated datasets after this
  change; rerun them before comparing.

**Tests and docs**
- New tests: `folds` validation, CV splits (every index once, stratified proportions,
  determinism), stratified train/test split, `can_stratify`, `val_split`, `test_idx`
  aligned with `y_true` in both modes, `store_runs` keeping folds apart; every repository
  config is also loaded through `config.py`; `tests/test_data_generate.py` covers
  `dataset_seed`, the UCI registry and the downloader's `prepare` without network.
- Docs: `Konfiguracja` (folds, ready configs), `Formaty danych` (new columns), `Badania`
  (final-run protocol, how to read the test tables), `Decyzje projektowe`, `Architektura`,
  `Słownik`, `Ograniczenia`, module pages, README section on datasets and licenses.

# Changes: reproducible `_rand` results, `rf_sklearn` without sklearn overhead (2026-12-02)

- `order = "random"` methods no longer depend on `n_repeats` or on the list of modes.
  The order generator is created in `fit()` and was consumed by every timed repeat, so the
  stored predictions came from the last repeat and the online mode continued from the
  state left by batch. `TreeOrder.reset_rng()` (`methods.base`) restores the state saved at
  the end of `_init_order`, and `ForestMethods.run` calls it before every timed call,
  outside the timing. Every repeat and mode now draws the same permutations as the first
  prediction after `fit()`, so the repeats also time identical work. Batch and online still
  draw differently (an `(n, T)` matrix vs one permutation per call). Outside the benchmark
  nothing changes.
- `rf_sklearn` is computed on `FastTree` instead of calling `rf.predict_proba` /
  `rf.predict`. `methods.voting.mean_proba` sums the trees' leaf probabilities in
  `rf.estimators_` order and divides by `T`, the same arithmetic as scikit-learn, so the
  predictions and the vote distribution are identical (tests compare with `rf.predict` and
  `rf.predict_proba`). With 501 trees, `max_depth = 5`, one sample took 12.8 ms through
  scikit-learn (input validation + joblib) and takes 1.4 ms now; batch is about the same
  (0.060 s vs 0.054 s for 4000 samples). `speedup_vs_rf` in the online mode measured mostly
  that call overhead; now it compares hard and soft voting in the same implementation.
  In regression `SklearnRFReg` is now a `FullAveraging` subclass named `rf_sklearn`
  (`rf.predict` of a regression forest is that mean). Name, `method_type` and `analysis/`
  are unchanged.
- Removed the leftover `backfill_params` tests from `tests/test_method_params.py` (the
  one-off script itself was removed earlier) and the dangling `[[backfill_params]]` link
  from `docs/Formaty danych.md`.
- New tests: `_rand` results equal for `n_repeats = 1` and `3` and with or without an
  earlier batch run (GLEE, IB, `ib_reg`), `reset_rng` with `seed = None`, `rf_sklearn` =
  `rf.predict` / `rf.predict_proba` (2 and 3 classes, regression), batch = online.
- Results files: rows of `rf_sklearn` and of `_rand` methods written before this change
  come from the old code (`speedup_vs_rf` online included the scikit-learn overhead,
  `_rand` predictions came from the last of `n_repeats` draws). Rerun them before comparing
  with new rows; the run identity is unchanged, so a rerun replaces them.

# Changes: method parameters in the results file (2026-12-01)

- Every results row now has `method_type` (the `[[methods]].type` key, e.g. `hyper`) and
  `params`: all constructor arguments of the method, defaults included, as canonical JSON.
  Before, the parameters lived only in the method name (`HYPER_pi98_np1000_shuf`) and were
  parsed back with a regex. `method` stays the label and the row identity; the new columns
  are in `ROW_COLS`, so `store_runs` / `--resume` behave as before.
- `methods.base`: `InferenceMethod.__new__` records the constructor arguments
  (`init_params`) from the `__init__` signature, so no subclass needs changes;
  `method_params` / `params_json` serialise them. `methods.registry.method_type`.
- `benchmarking.storage.expand_params(df)`: `params` expanded into `p_<name>` columns.
- `analysis/tradeoff.py`: `family_key` / `families` group method families by type and
  parameters other than `pi` / `k` instead of by name; files without `params` fall back to
  the old name regex. Used by `at_agreement` and by `evaluation.run_metrics` / `calibrate`.
- `src/backfill_params.py`: fills `method_type` / `params` in older results files by
  rebuilding the methods from each row's `config` at its `git_rev` and matching names.

# Changes: demo, IB tables, config cleanup (2026-12-01)

- `demo/demo.py`: the smallest use of the methods without the benchmark: trains a 501-tree
  forest on `make_classification`, compares `FullVoting`, `IBPruning`, `Hyper`, `Glee`,
  `MarginEarlyStop` and `Own` (accuracy, agreement with the full forest, mean trees) and
  predicts one sample. Run from the repo root: `python demo/demo.py`.
- `data/tablice/`: 14 more IB threshold tables in the trimmed format (`t_i <= T/i`):
  `T501_L2` and `T501_L3` for `pi` 0.95 / 0.99 / 0.995, `T501_L4` and `T201_L5` for
  0.95 / 0.98 / 0.99 / 0.995, so configs with other `pi` or 4 classes do not need
  `generate_table` first.
- `configs/classification_all.toml` and `configs/classification_quick.toml` removed; the
  per-group configs (`*_config_full`, `*_config_simple`, `*_config_params`) replace them.
  README, docs and module docstrings now use `configs/binary_config_full.toml` as the example.
- Docs: `SKIP_EXISTING` in the config module note; `forest_memo` sharing in the HYPER,
  MARGIN, regression and own_reg notes; `glee_table` cache; `SklearnRF.predict_votes_*`.

### Merge with `main`
- IB tables: both branches stored them in the `t_k <= T/k` box. `main`'s implementation
  (`24b0e25`, extended by `multiclass = k` in `031242c`) is kept, since taking this
  branch's would have meant redoing `031242c`. The tables in `data/tablice/` already have
  this shape. This branch's `sorted_rests` / `table_info` and the test rejecting dense
  tables are dropped, because `main` crops dense tables on load.
- HYPER / OWN: `main`'s `full` / `anonymous` / `identified` tables are computed through
  `forest_memo`; the key adds the mode, `T` and `k`.
- `configs/multiclass_config_params.toml`: `multiclass = 2` instead of `"pair"`, so the names
  are `_top2` like in the other configs. `data/results/multiclass_params.parquet` was computed
  before the merge and still has the `_pair` names.

# Changes: parameter-study configs (2026-11-30)

- `configs/binary_config_params.toml`, `configs/multiclass_config_params.toml` and
  `configs/regression_config_params.toml`: how method parameters affect the decisions
  (`agree_full`, `agree_full_minclass`, `trees_frac`) and timings (`speedup_vs_full`).
  `pi = 0.98` everywhere; each block changes one parameter of a method's base variant
  (`n_prior`, `smooth`, `_mass`, `_bal`, `_val`, `min_votes`, `_cp`, `fpc`, `_soft`, `lam`,
  `glee`, MARGIN `k` / `ranking`, `delta_std`, `calibrate`, `t_min`, `nu0`, own_reg
  `n_prior`) and comes in all three tree orders (fixed, `_shuf`, `_rand`); MARGIN* have no
  order.
- Datasets: `*_check` + `hard_nonlinear` / `imbalanced` (binary), `multi_hard_nonlinear` /
  `multi_imbalanced` / `multi_noisy_labels` (multi-class), `reg_hard_nonlinear` /
  `reg_noisy` (regression). 3 seeds, `n_repeats = 3`, `n_online = 500`, no `rf_sklearn`
  (its online pass is 10–17 s); results in `results/*_params.parquet`.
- Sized to 30 minutes each from a measured seed-1 run; full runs took about 8 / 9.5 / 9
  minutes per seed (about 24 / 28 / 27 minutes per config). Variants that did not fit were dropped (binary: `HYPER n_prior = 5000`, GLEE
  `one_sided = false`, MARGIN `k = ±0.5` / `_acc`, `MARGINWC_pi98_val`, OWN `lam = 0.25 / 0.75`).
- `glee_reg` with `t_min = 2` is left out: its calibration gives `pi_adj = 1`, so it never
  stops before all 501 trees; the config has `t_min = 30` instead.

# Changes: faster benchmark runs (2026-11-30)

Results (`y_pred`, `n_used`, `y_proba`) are bit-for-bit identical to the previous code
(checked on `classification_quick` and `regression_config_full` with seed 1); only the
work that was repeated is gone.

### Shared calibration per forest (`forest_memo`)
- `methods.base.forest_memo(rf, key, compute)`: a result computed once per forest and key,
  stored in a `WeakKeyDictionary` (freed with the forest, recomputed after refitting) and
  marked read-only, so a method cannot change it for the others. `array_key` fingerprints
  the data in the key (shape, dtype, blake2b of the bytes).
- Out-of-bag predictions (`oob_predictions`) are computed once per forest and row sample.
  Before, HYPER, every OWN variant and every MARGIN* method passed all trees over the same
  20 000 training rows again (about 10 passes per forest in `classification_quick`, about
  19 in `regression_config_full`); now it is one pass per distinct `n_max`.
- Validation-set predictions (`val_votes`, `val_predictions`): one pass per forest instead
  of one per `calib = "val"` method.
- Also shared: MARGIN's tree ranking (`rank_trees`), HYPER / OWN threshold tables for the
  same prior (OWN with and without `glee`), regression `oob_paths`, and `pi_adj` of
  variants that differ only in tree order (`_rand`). `glee_table` is cached by its
  arguments.

### Results file: parts, one merge
- `BenchmarkSuite.add` writes each run to a small part file in `<out_file>.parts/`;
  `save()` merges all parts into the results file with one read and one write. Before,
  every run re-read and rewrote the whole file (hundreds of MB with `y_proba`), so the cost
  grew quadratically. Parts left by an interrupted run are merged by the next
  `BenchmarkSuite` for the same file.
- `store_runs` merges any number of frames in one pass (later frame wins, as before).

### Resume: `--resume` / `skip_existing = true`
- `python testing.py <config> --resume` (or `[benchmark] skip_existing = true`) skips
  methods whose rows with the same run settings are already in `out_file`; a forest with
  nothing left to compute is not even trained. `StoredRuns` reads only the identity columns;
  the identity is built before training from the metadata and `run_settings` (shared with
  `Benchmark`). Timings of methods added this way come from another session.

### `y_proba` from the timed call
- Classification methods have `predict_votes_batch` / `predict_votes_one` (predictions plus
  the queried trees' votes, the same pass as `predict_*`) and `proba_from_votes`.
  `ForestMethods.run` times `predict_votes_*` and builds the vote distribution from the last
  timed repetition, outside the timer. The extra pass after the `n_repeats` measurements
  and the RNG-state replay are gone.

### Log
- The per-forest line shows train, fit (sum) and run time and the three slowest fits.

### Measured (seed 1, `n_repeats = 1`, old and new code run back to back on an idle machine)
- `classification_quick` (3 datasets, 2 forests each): 5 min 48 s → 2 min 41 s.
- `regression_config_full` on `reg_check` and `reg_small`: 2 min 16 s → 1 min 41 s; most
  of the remaining fit time is calibrations that really differ (other `pi`, `_ncal`).
- `time_s` unchanged (median ratio new/old 0.92–0.99 per mode). Configs with
  `n_repeats = 4` and large results files gain more from the single merge.


# Changes: review remarks (2026-11-30)

### IB pruning: tables only for possible states
- Sorted votes with a sum `<= T` satisfy `i * t_i <= T`, so the threshold table now has shape
  `(T//2+1, T//3+1, ..., T//l+1)` instead of `(T+1,)^(l-1)` (`table_shape`), and
  `generate_table` loops only over rival tuples that some vote state can reach
  (`2 t_2 + t_3 + ... <= T`). The recursion (already sorting the rivals) is
  unchanged. All tables in `data/tablice/` were recomputed; on every reachable cell they are
  identical to the old ones (`T501_L3_pi98`: 251 × 168 cells instead of 502 × 502).
- `IBPruning.fit` checks `T` and `l` stored in the file and the shape `table_shape(T, l)`.
- Superseded by the merge with `main` (2026-12-01): `main` had the same table format from
  `24b0e25` (`sorted_states`, `fit_table`, `IBTable`), and its code was kept. Old dense
  tables are cropped on load instead of being rejected.

### New option (own suggestion): GLEE with soft voting
- **`Glee(voting="soft")`** (name suffix `_soft`, e.g. `GLEE_pi98_soft_rand`): `p̂` is the
  mean class probability of the queried trees' leaves instead of the vote share. The Wald
  interval uses the sample variance of `d = p_leader - p_runner_up` per tree (for 2 classes
  exactly `p̂ - z s / sqrt(n) > 0.5`), with the same FPC and `min_votes`; the prediction is
  the argmax of the mean probabilities, i.e. an approximation of `rf.predict`. With pure
  leaves (unlimited depth) and 2 classes it equals hard GLEE (tested). On a 2-class test
  forest (51 trees, `max_depth = 4`, `pi = 0.95`): about the same number of trees, `agree_rf`
  0.994–0.998 instead of 0.976–0.982. `voting = "soft"` with `interval = "exact"` is an error.
- `FastTree` gained `leaf_proba` / `predict_proba`; `_ask_trees(..., proba=True)`.
- Added `GLEE_pi98_soft_rand` to `classification_all`, `binary_config_full`,
  `multiclass_config_full` and `multiclass_config_simple`.

### MARGIN
- The variant with the corrected formula is `margin_wc` with `rule = "normal"`
  (`T (1 - mu + k sigma)`); the paper's `margin` stays. `MARGINWC_k2_norm` is now also in
  `multiclass_config_full` and `multiclass_config_simple`.


# Changes: MARGINPI (2026-11-29)

### New method (own suggestion, not from the paper)
- **`margin_pi` (`MarginPi`, name `MARGINPI_pi98`)**: MARGIN's tree ranking, but `N*` is the
  smallest number of ranked trees from which the agreement with the full forest on the
  calibration set (out-of-bag or `calib = "val"`) stays `>= pi`, instead of
  `N* = T (mu + k sigma)`. The paper's formula has no derivation and grows with the mean
  margin, so it gives almost the whole forest on easy datasets and too few trees on hard
  ones. On `make_classification` (201 trees, `pi = 0.98`): 11–17 trees instead of 178–185
  on an easy binary dataset, 178–183 instead of 92–97 on a hard 4-class one (agreement
  0.960–0.968 with `MARGIN_k0`, 0.989–0.991 with `MARGINPI_pi98`). Added to `config.toml`,
  `classification_all`, `classification_quick` and `binary_config_full` (oob and val).
- **`margin_wc` (`MarginWorstCase`, names `MARGINWC_pi98`, `MARGINWC_k2_norm`)**: `N*` from a
  pessimistic margin. A sample with a lead of `L` out of `m` votes keeps its decision for any
  subset of more than `m (1 - M)` trees, so `rule = "quantile"` takes the `pi`-quantile of
  these per-sample tree counts (leader vs runner-up margin, all calibration samples), and
  `rule = "normal"` uses `T (1 - mu + k sigma)` with MARGIN's `mu, sigma`. The worst-case
  bound is very conservative: 139–178 trees on the easy binary dataset where `MARGINPI_pi98`
  needs 3–17, and almost the whole forest (197–201 of 201) on the hard ones. With
  `calib = "val"` its `N*` is never below MARGINPI's at the same `pi` (tested). Added to the
  same configs (oob, val, normal).
- `MarginEarlyStop`, `MarginPi` and `MarginWorstCase` share `RankedVoting` (calibration set
  and ranking).
  Non-default rankings now add a name suffix (`_acc`, `_norank`); default names are unchanged.

# Changes: multi-class rule for k classes (2026-11-29)

- `ib_pruning`, `hyper`, `own`: `multiclass` accepts an integer `k >= 2` besides `"full"`.
  The stopping rule looks at the leader and its `k - 1` strongest rivals and ignores the
  other classes (`base.stop_top`); with `l <= k` the table is for `l` classes. `"pair"` is
  still accepted as `k = 2` and gives the same predictions, tables and stopping times as
  before, but the default name suffix is now `_top{k}` for every fixed `k`, so the old
  `*_pair` methods are named `*_top2` (`IB_pi98_top2`, `HYPER_pi98_top2_val`, ...). Old
  result files keep the `_pair` names.
- IB: table `T{T}_L{k}`; `k = l` gives the same results as `"full"`. `T51_L3_pi95.npz`
  added for the tests.
- `hyper`, `own`: new option `rivals` for `multiclass = k`.
  - `"anonymous"` (default): one prior per leading class, rivals without identity (the
    histogram is averaged over rival permutations; `topk_prior`, `topk_table`). For `k = 2`
    this is exactly the old `pair_prior` / `pair_table` (replaced).
  - `"identified"` (suffix `_id`): a separate prior and `hyper_table` for every subset of
    `k` classes seen in the calibration votes; unseen subsets use the uniform-prior (IB)
    table (`subset_priors`, `subset_tables`). With `k = l` it equals `"full"`. Slow: up to
    `C(l, k)` tables instead of `l`, with as much memory.
  - `MAX_CELLS` applies to `(T+1)^(k-1)`, so with 501 trees `k <= 3`.
- GLEE (and the GLEE rule of `own`) stays a leader vs runner-up rule.
- Configs: `multiclass = "pair"` → `multiclass = 2`; `*_top3` variants added to the
  multi-class configs (`HYPER_pi98_top3_id` only in `multiclass_config_full.toml`).

# Changes: correctness review (2026-11-28)

A review of the methods against `classification_all.parquet` (21 datasets × 10 seeds) and
new regression runs (8 datasets × 2 seeds, `max_depth` 5 and none). Defaults of the
literature methods are unchanged, except where the old behaviour was a bug.

### Fixes
- **Regression calibration `"oob"` was optimistic** (`calibration.oob_paths`). Path positions
  after the sample's `m` out-of-bag outputs were drawn from the same `m` outputs, including
  the ones already at the start of the path, so the mean of `T` outputs was pulled toward
  the prefix mean. The simulated error at the stopping time was 2–3 times too low (0.8%
  instead of 2.3% on exactly normal outputs, `pi = 0.98`). Paths are now a plain bootstrap
  of the sample's outputs. `own_reg` had `pi_adj = pi` on every dataset (2.4% violations on
  average); it now calibrates (2.0%). Test: `test_oob_paths_do_not_shrink_distance_to_full_mean`.
- **`ib_reg` default `t_min` 2 → 10.** With deep trees 2–4% of tree pairs give identical
  outputs, so `S_2 = 0` stops the sample after two trees (75–80% of those wrong). With
  `t_min = 2` the calibration then gave `pi_adj = 1`, i.e. the full forest, silently.
  `SequentialRegression.fit` now warns when `pi_adj = 1 > pi`.
- **GLEE minimum counts all queried trees**, as in the paper ("some minimum number of models
  have voted"), not only the leader's and runner-up's votes. Same for `own` with
  `glee = true`: the GLEE rule is now checked next to the HYPER table (`merge_glee` removed).
  Two classes: identical results.

### New options (own suggestions, not from the papers)
- `glee`, `own`: `interval = "exact"` (Clopper–Pearson instead of Wald, suffix `_cp`). With
  unanimous votes the Wald interval has width 0, so GLEE stops exactly at `min_votes = 15`
  (70–100% of samples on easy binary datasets, disagreement 0.4% at `pi = 0.98`). The exact
  interval needs no minimum: 6 trees for unanimous votes at `pi = 0.98`.
- `hyper`, `own`: `prior_balance = "balanced"` (suffix `_bal`) weights each leading class
  equally in the prior. HYPER's `pi` is an average over samples: on imbalanced data it stops
  after 1 tree and drops 36–60% of the full forest's minority predictions. `_bal` removes
  that loss; in HYPER it raises overall disagreement (to 2.6% on `hard_nonlinear`), in `own`
  it does not.

### Performance
- **IB threshold tables have shape `(T//2+1, T//3+1, …, T//l+1)` instead of `(T+1)^(l-1)`**
  (`ib_pruning.table_shape`). Lookups index with sorted rival votes whose sum is at most `T`,
  so the k-th rival has at most `T // k` votes (the bound from the paper); the rest of the
  dense table was never read. Cells: 1.06 M → 45 k for `T = 101, l = 4`, 11 bn → 16 M for
  `T = 101, l = 6`, 127 M → 5.3 M for `T = 501, l = 4`. `generate_table` now loops only over
  reachable rival tuples (`sorted_states`), not over all of `(T+1)^(l-1)`; generation time
  is unchanged (the recursion dominates). Thresholds are identical cell by cell (checked
  against the old generator for `T = 51, 101` with `l = 3, 4` and `T = 501, l = 3`).
  `load_table` returns `IBTable(threshold, pi, T, l)` and crops old dense files, so the files
  in `data/tablice/` stay valid; `IBPruning.fit` checks `T`, `l` stored in the file, because
  the box shape does not determine `T` (100 and 101 give the same shape for `l = 2, 3`).
- **IB table generation keeps rivals sorted in every recursion step**
  (`ib_pruning.win_probability`). With the uniform prior the result does not depend on the
  order of classes 1..l-1, so permutations of a state now share one cache entry. States:
  4.78 M → 0.84 M for `T = 101, l = 4`, 21.2 M → 10.6 M for `T = 501, l = 3` (no change for
  `l = 2`). Tables are identical, so the files in `data/tablice/` stay valid.

### Analysis
- `agree_full_minclass` (worst class of the full forest) and `trees_min` in
  `analysis/metrics.py` and `analysis/evaluation.py`. In `analysis/binary.py` the per-class
  tree counts are renamed `trees_minority` / `trees_majority`.

# Changes: own methods, regression variants, pairwise multi-class rule

Adds what the project's design document ("Projekt zespołowy: laboratorium 2") describes
beyond the four literature methods. The existing methods are unchanged: with their default
parameters IB pruning, HYPER, GLEE, the margin method, `full_voting` and `rf_sklearn` return
the same predictions and tree counts as before (24 method runs compared, batch and online).

## New methods

| `type` | Class | What it is |
|---|---|---|
| `own` | `Own` ([own.py](src/methods/own.py)) | HYPER with the prior `lam * P_OOB + (1 - lam) * P_uniform`; `glee = true` stops when HYPER or GLEE allows it |
| `full_averaging` | `FullAveraging` ([regression.py](src/methods/regression.py)) | mean of all trees of a regression forest (reference) |
| `ib_reg` | `IBRegression` | regression IB pruning: Student-t predictive interval |
| `glee_reg` | `GleeRegression` | regression GLEE: normal interval with finite population correction |
| `own_reg` | `OwnRegression` ([own.py](src/methods/own.py)) | regression IB pruning with a prior on the output variance, estimated from out-of-bag predictions |

## New options on existing methods

- `multiclass = "pair"` on `ib_pruning`, `hyper` and `own`: the stopping rule compares the
  leader with the runner-up on binary tables, for any number of classes. The default
  `"full"` is the previous behaviour.
- `order = "shuffled"`: one random permutation of the forest drawn in `fit`. `hyper` and
  `glee` now accept `order` and `seed` like `ib_pruning` did.

## Benchmark

- `[benchmark] task = "classification" | "regression"` (default classification) selects the
  forest type. Method blocks of the other task are skipped.
- Regression results have `mae`, `rmse`, `r2`, and `agree_*` / `mad_*` / `maxdiff_*` against
  `rf_sklearn` and `full_averaging`; `agree_*` counts predictions within the method's
  `delta` of the reference.
- `[benchmark] drop_columns` lists dataset columns that are not features (default
  `["year", "CO"]`, the extra columns of `gas_turbine`).

## Decisions the document leaves open

- **Binary prior for the pairwise HYPER rule.** Built per leading class from the
  out-of-bag samples in which that class is among the top two
  ([implementacja.md, 5.5](implementacja.md)). For two classes and odd `T` it reproduces
  the full table's predictions exactly.
- **`glee_reg` default `t_min`.** The document only requires `t_min >= 2`. The default is
  the classification GLEE's 15 / 30 / 45, because with `t_min = 2` the normal quantile lets
  the rule stop after 2–3 trees (`agree_full` 0.80–0.94 at `pi = 0.98` in the trial runs).
- **`delta_std`.** An alternative to the absolute `delta`, in standard deviations of
  `y_train`, so one config block makes sense across datasets with different target scales.
- **`own_reg` default `nu0 = 5`.** The document tunes it on a validation set; that tuning
  is not implemented.

## Not implemented from the document

Calibrating `pi` / `k` to a common disagreement rate on a validation set, the statistical
tests, the Numba tree evaluator, and ensembles other than scikit-learn random forests
(bagging, IVoting).

## Verification

- Each stopping rule checked against a direct evaluation of the document's formulas on
  per-tree outputs: (2) for `ib_reg`, (6) for `glee_reg`, (10)–(11) for `own_reg`
  (identical tree counts, predictions equal to rounding).
- `own` with `lam = 1` gives HYPER's table; with `lam = 0` it gives IB pruning's
  predictions and tree counts; with `glee = true` the tree count per sample equals the
  minimum of HYPER's and GLEE's.
- Batch and online predictions agree for every new method.
- `testing.py` run end to end for binary, 5-class and regression data (501 trees).
- No unit tests were added, and `mypy` was not run (it is not installed here).

---

# Changes: type hints, short docstrings, `implementacja.md`

No behaviour change: every method returns the same predictions and tree counts as before.

- **Type hints** on every function and method in `src/` (except the `testing.py` script,
  which has no functions). Shared aliases live at the top of
  [src/methods/base.py](src/methods/base.py): `Features`, `IntArray`, `FloatArray`,
  `BoolArray`, `Labels`, `Prediction`, `Order`. Option sets are `Literal` types, with the
  runtime tuples derived from them (`RANKINGS` from `Ranking`, `SUPPORTED_MODES` from `Mode`).
  Attributes that `fit` sets are declared on the classes.
- **Docstrings** are one or two lines, or removed where the name and types already say it.
  The long explanations moved to the new [implementacja.md](implementacja.md) (Polish, like
  the docstrings it replaces), organised by module; module docstrings point to the chapter.
- Small changes that came with the typing:
  - `InferenceMethod.pi` is declared on the base class (`None` for methods without a
    confidence level), so the benchmark no longer uses `getattr`.
  - `SequentialPruning.fit` now takes `y_train` like every other `fit`.
  - The scalar stop checks (`czy_stop`, `_stop_one`) return a Python `bool`.
  - `FastTree` is exported from `methods`, `Mode` from `benchmarking`.
- **Verification:** the 201 recorded arrays (predictions, tree counts, fitted tables) are
  identical; `testing.py` runs end to end; `mypy --disallow-untyped-defs` reports no
  errors. scikit-learn ships no type information, so its objects are checked as `Any`.

---

# Changes: fast tree evaluation, incremental results, requirements split

Phase 1 of the production-readiness review. No method changes its predictions.

## 1. Fast tree evaluator

`tree.predict` from scikit-learn validates its input and converts it to `float32` on every
call. For one sample that is about 65 µs of a 68 µs call, and every method here calls trees
one at a time, so the benchmark mostly measured that overhead.

[src/methods/base.py](src/methods/base.py) now has:

| Piece | What it does |
|---|---|
| `FastTree(estimator)` | precomputes each leaf's class (`argmax` of the leaf values, as `tree.predict` does); `predict(X)` is `tree_.apply` plus a table lookup and returns class indices |
| `fast_trees(rf)` | list of `FastTree` for a forest, cached per forest so all methods fitted to it share one list |
| `to_float32(X)` | the one conversion per prediction call |
| `InferenceMethod._X32(X)` | `to_float32` plus a shape check (`FastTree` does not validate) |

`InferenceMethod.fit` sets `self.trees = fast_trees(rf)`, so `FixedVoting`,
`SequentialPruning` (both orders), the margin method and the out-of-bag code in
[src/methods/oob.py](src/methods/oob.py) all use it. `SequentialPruning.predict_batch` also
keeps the features of the still-active samples and copies them only when a sample stops.

`rf_sklearn` is unchanged: it is still scikit-learn's own `rf.predict`.

Measured on 501 trees of depth 5 (single runs, same machine, before → after):

| | batch | online, per sample |
|---|---|---|
| `full_voting`, 6,000 × 10 | 0.165 s → 0.133 s | 20.2 ms → 1.59 ms |
| `IB_pi98`, 6,000 × 10 | 0.053 s → 0.034 s | 1.60 ms → 0.17 ms |
| `IB_pi98_rand`, 6,000 × 10 | 5.34 s → 1.10 s | 1.47 ms → 0.20 ms |
| `full_voting`, 150 × 2,000 | 0.250 s → 0.009 s | 34.6 ms → 1.57 ms |

Consequences for reading results:

- `speedup_vs_rf` is much higher than before, most of all online, where `rf.predict` still
  pays its own per-call overhead (about 20 ms per sample).
- Tree evaluation is now cheap enough that the stopping-rule bookkeeping shows. On very
  small batches (`wide_p_gt_n`, 150 test rows) the early-stopping methods are slower in
  batch mode than `full_voting` (`speedup_vs_full` about 0.4–0.6), although they query a
  third to a half of the trees.
- Results produced before this change are not comparable in the timing columns.

## 2. Results are saved as they are produced; forests are released

- `benchmark_suite(out_dir=...)`: `add()` writes the run's `.npz` and rewrites the `.csv`
  tables (through a temporary file, so an interrupted write leaves no truncated table).
  `save()` without an argument uses the same directory. There is no resume yet: a restarted
  benchmark recomputes everything.
- `benchmark.release()` drops the forest, the training data and `X_test`. `results()`,
  `summary()` and `save()` keep working; `run()` raises. `testing.py` calls it before
  `suite.add(b)`, so the suite no longer holds every forest and dataset until the end.
- To make that possible `benchmark` keeps its own `names`, `T`, `classes` and `pi_levels`
  (name → `pi` of the methods that have one) instead of reading them from `models`.
- `benchmark.results(mode)` is computed once per mode and cached.

## 3. Repository hygiene

- `src/__pycache__/decision_tree.cpython-315.pyc` removed from git (its source file no
  longer exists; `__pycache__/` was already in `.gitignore`).
- `requirements.txt` now lists only the five runtime packages (UTF-8; it used to be a UTF-16
  `pip freeze` of 50 packages). `requirements-dev.txt` adds ipykernel, matplotlib and
  seaborn for the notebooks and `# %%` cells. Transitive dependencies are no longer pinned.
  `setup_windows.bat` installs `requirements-dev.txt`.
- Python requirement corrected from 3.11 to 3.12 in the README and `setup_windows.bat`:
  the pinned numpy 2.5.4 and scipy 1.18.1 require 3.12.

## 4. Verification

- Before the change, predictions and tree counts of every method (batch and 100 online
  samples) were recorded on four datasets (2, 3 and 4 classes, 10 to 2,000 features),
  including both random-order variants, plus the fitted HYPER tables and margin rankings.
  After the change all 201 arrays are identical.
- `testing.py` run end to end on four binary datasets × 3 seeds with the default config.
- Checked directly: files exist after each `add()`, `results()` is unchanged by
  `release()`, the forest is garbage-collected after `release()`, a wrong feature count
  raises `ValueError`.

There is still no automated test suite; these checks were run by hand.

---

# Changes: margin-based early stopping (Barbareschi, Emmanuele)

Adds the method from Barbareschi, Emmanuele, *A Margin Based Early-Stopping Approach for
Random Forest Classifiers* (DSN-W 2025, DOI 10.1109/DSN-W65791.2025.00050), removes the code
duplication it would otherwise have created, and fixes one bug found in HYPER on the way.

Note on naming: the request said "hyper method", but HYPER (Soto et al., 2016) was already in
the project and the attached paper describes a different method. That method is what was
added, under the name `margin`.

This file was `chages.md`; it is renamed to `changes.md` (history kept with `git mv`).

## 1. New method: `margin`

New module [src/methods/margin.py](src/methods/margin.py), registered as `type = "margin"` in
[src/methods/registry.py](src/methods/registry.py) and added to [config.toml](config.toml)
with `k = 0.0`.

```
margin of a sample     M  = (v_c - v_c*) / N            (sec. II-B)
trees used at runtime  N* = N · (mu + k · sigma)        (sec. III-A)
```

`v_c` = votes for the true class, `v_c*` = votes for the best other class, `mu` / `sigma` =
mean and standard deviation of `M` over correctly classified calibration samples.

Offline (`fit`): rank the trees, compute `mu`, `sigma` and `N*`.
At prediction time: every sample is voted on by the first `N*` trees of the ranking.

| Piece | What it does |
|---|---|
| `predykcje_kalibracyjne(rf, X_train, y_train, n_calib)` | calibration set: per-tree out-of-bag predictions on the training data (`-1` where a tree saw the sample) and true class indices |
| `margines(votes, y)` | margin of every sample |
| `statystyki_marginesu(votes, y)` | `mu`, `sigma` over correctly classified samples |
| `liczba_drzew(T, mu, sigma, k)` | `N*`, rounded to the nearest integer and kept within `[1, T]` |
| `spadek_marginesu(pred, y, l)` | MeanD-M score of every tree: mean drop of the margin when that tree is removed |
| `trafnosc_drzew(pred, y)` | single-tree accuracy (alternative ranking) |
| `ranking_drzew(pred, y, l, ranking)` | tree order for `"mean_d_m"`, `"accuracy"` or `"none"` |
| `MarginEarlyStop(k, ranking, n_calib, name)` | the method; results are named `MARGIN_k0`, `MARGIN_k-0.5` etc. |
| `MarginEarlyStop.set_k(k)` | changes `k` (and `N*`) after `fit` without recalibrating |

### Implementation choices that go beyond the paper's text

- **Calibration set.** The paper takes `T_off` = half of the test set and evaluates on the
  other half. Here `T_off` is the training data with out-of-bag votes (each sample is voted on
  only by trees that did not see it), so the whole test set stays for measurement, as for the
  other methods. Consequences: the margin is divided by the number of trees that voted for the
  sample (about 37 % of the forest) instead of `N`, and the forest must use `bootstrap=True`.
- **MeanD-M is computed in one pass.** The paper describes it as "for each tree, evaluates the
  average reduction in terms of margin", then ranks. That is what is implemented: one score per
  tree against the full forest. The original MeanD-M paper (Yang et al., 2012) was not
  consulted, so an iterative variant (re-scoring after each removal), if that is what it
  defines, is not implemented.
- **A tree's score is averaged over the samples it votes on** (its out-of-bag samples).
- **Other rankings.** The paper lists similarity-based, accuracy-based and margin-based
  ranking as options. `accuracy` and `none` (forest order) are available next to `mean_d_m`;
  similarity-based ranking is not specified in the paper and is not implemented.
- **"Correctly classified"** means the majority vote (`argmax`, as in `full_voting`) equals
  the true class.
- **Rounding of `N*`** is not given in the paper: nearest integer, kept within `[1, N]`.
- **Tuning `k` after deployment.** The paper says `k` can be raised or lowered on-board
  depending on observed accuracy but gives no algorithm. `set_k` makes the change possible;
  no tuning policy is implemented.
- **`n_calib` (default 20000)** limits the calibration samples, like `n_prior` in HYPER.
- **No `pi`.** The final `agree_full ≥ pi` check in `testing.py` does not cover this method.

### What to expect from it

- It is a static method: the same `N*` trees for every sample. IB pruning, HYPER and GLEE
  decide per sample.
- `N*` grows with the mean margin, so the method keeps more trees on easy datasets than on
  hard ones, as the paper's formula says.

## 2. Interface change: labels reach `fit`

The margin needs true labels, which no method needed before.

- `InferenceMethod.fit(rf, X_train=None, y_train=None)` in [src/methods/base.py](src/methods/base.py);
  `IBPruning`, `Hyper` and `Glee` take the extra argument and ignore it.
- `methods_rf(rf, methods, X_train=None, y_train=None)` in
  [src/benchmarking/forest_methods.py](src/benchmarking/forest_methods.py) passes both to every method.
- [src/testing.py](src/testing.py) passes `y_train`.

Existing calls without `y_train` keep working; `MarginEarlyStop` raises a clear error if the
training data or labels are missing.

## 3. Redundancy removed

| Before | After |
|---|---|
| `FullVoting` had its own `predict_batch` / `predict_one` loops; the margin method needs the same loops over a subset of trees and would have copied both | new `FixedVoting` base class in `base.py` owns both loops and votes with `self.voters`; `FullVoting` is now only a name (all trees), `MarginEarlyStop` only sets `voters` |
| the out-of-bag code (bootstrap indices, random subsample, data checks) lived inside `hyper.py`; the margin method needs the same thing per tree and would have copied it | new module [src/methods/oob.py](src/methods/oob.py): `probka_uczaca`, `predykcje_oob` (generator, one tree at a time) and `glosy_oob`; `hyper.py` imports `glosy_oob` |
| two change logs would have existed (`chages.md` and the requested `changes.md`) | one file, `changes.md` |

`FullVoting` runs the same loop as before (same statements, `self.voters` is the same list as
`self.trees`), so the reference timings do not change.

Left as is on purpose:

- `MarginEarlyStop` is not a `SequentialPruning` subclass. That loop checks a stop rule after
  every tree for every sample, which a fixed `N*` does not need.
- The example class `PierwszeK` in `instrukcja.md` (chapter 10) still implements both predict
  methods itself, because it illustrates the `InferenceMethod` contract.
- `src/__pycache__/decision_tree.cpython-315.pyc` is still tracked in git although `*.pyc` is
  ignored and no `decision_tree` module exists. Not removed; it is unrelated to this change.

## 4. Bug fixed in HYPER (found while testing)

`prior_z_glosow` in [src/methods/hyper.py](src/methods/hyper.py) smooths the prior with
`scipy.ndimage.uniform_filter`, which can leave values around `-1e-20` where the result should
be 0. `tablica_hyper` then took the logarithm of a negative number, the whole threshold table
became `nan`, and HYPER silently stopped only when the remaining trees could no longer change
the winner. The prior is now clipped at 0 after smoothing (one line).

| forest | HYPER_pi98 before | after |
|---|---|---|
| 501 trees, 2 classes | 20.2 trees, agree_full 0.9815 | identical |
| 501 trees, 3 classes | 352.9 trees, agree_full 1.0000 | 47.6 trees, agree_full 0.9785 |
| 101 trees, 3 classes | 75.5 trees, agree_full 1.0000 | 31.4 trees, agree_full 0.9930 |
| 60 trees, 4 classes | 44.9 trees, agree_full 1.0000 | 21.7 trees, agree_full 0.9940 |

(`make_classification` data, depth 5.) No two-class case tested was affected, so the binary
results reported below for HYPER in earlier sections still hold. Any earlier HYPER result with
3 or more classes should be re-run.

## 5. Documentation

- [README.md](README.md): intro, config keys, new section "Margin-based early stopping",
  default method list, "adding a method" (`FixedVoting`, `y_train`), project layout.
- [instrukcja.md](instrukcja.md): new chapter 2c, method table, flow diagram, config example,
  notes on tree order, `FixedVoting`, the out-of-bag module and the `fit` signature.

## 6. Verification

Run with temporary scripts (no test files were added to the repository).

- **MeanD-M and accuracy scores = brute force.** For random predictions with missing votes
  (2, 3 and 5 classes), every tree's score matches removing the tree and recomputing the margin.
- **Out-of-bag refactor.** `glosy_oob` returns the same votes as the version in the previous
  commit (2 and 4 classes, with and without subsampling); the calibration predictions sum to
  the same votes; non-consecutive class labels are mapped to class indices correctly.
- **`FullVoting`** gives the same predictions as a direct vote count, with `n_used = T`.
- **`MarginEarlyStop`**, all three rankings, 2 and 4 classes: batch and online give identical
  predictions; `n_used = N*` for every sample; predictions equal a direct vote of the first
  `N*` ranked trees; `N*` is monotone in `k`; a very large `k` reproduces `full_voting`.
- **`testing.py` end to end** with the default method list, `binary_small` and
  `hard_nonlinear`, seeds 1–2 (datasets and output folder overridden in memory, config file
  unchanged). Mean over the four runs:

  | method | agree_full | trees_mean | speedup_vs_full batch | speedup_vs_full online |
  |---|---|---|---|---|
  | `IB_pi98` | 0.9843 | 29.7 | 2.20 | 16.5 |
  | `HYPER_pi98` | 0.9780 | 26.8 | 2.14 | 17.0 |
  | `GLEE_pi98` | 0.9920 | 37.6 | 2.14 | 13.2 |
  | `MARGIN_k0` | 0.9832 | 332.3 | 1.49 | 1.53 |

  At a similar `agree_full` the margin method queries about 11 times more trees than IB
  pruning, because it cannot stop early on easy samples.
- **Effect of `k`** (501 trees, depth 5, seeds 1–2, batch, at most 6000 test samples).
  Each cell is `N*` / agree_full / accuracy:

  | dataset (classes) | full_voting accuracy | k = -1.5 | k = -1 | k = -0.5 | k = 0 | k = 0.5 |
  |---|---|---|---|---|---|---|
  | `binary_small` (2) | 0.8633 | 155 / 0.983 / 0.860 | 221 / 0.983 / 0.860 | 286 / 0.992 / 0.862 | 352 / 0.995 / 0.862 | 418 / 0.997 / 0.863 |
  | `hard_nonlinear` (2) | 0.6871 | 112 / 0.942 / 0.703 | 179 / 0.952 / 0.698 | 246 / 0.965 / 0.692 | 313 / 0.971 / 0.689 | 380 / 0.978 / 0.686 |
  | `noisy_labels` (2) | 0.8028 | 138 / 0.979 / 0.802 | 206 / 0.984 / 0.802 | 274 / 0.987 / 0.802 | 342 / 0.992 / 0.802 | 409 / 0.994 / 0.802 |
  | `multi_small` (4) | 0.7233 | 58 / 0.937 / 0.737 | 121 / 0.948 / 0.733 | 184 / 0.962 / 0.728 | 247 / 0.977 / 0.725 | 310 / 0.983 / 0.730 |

  More trees and higher agreement with growing `k`, as in the paper's Fig. 4 and 5. Accuracy
  stays within about 1.6 percentage points of the full forest and is sometimes above it.
- **Effect of the ranking** at `k = -1` (same runs), agree_full / accuracy:

  | dataset | `mean_d_m` | `accuracy` | `none` |
  |---|---|---|---|
  | `binary_small` | 0.983 / 0.860 | 0.983 / 0.860 | 0.992 / 0.858 |
  | `hard_nonlinear` | 0.952 / 0.698 | 0.954 / 0.698 | 0.977 / 0.692 |
  | `noisy_labels` | 0.984 / 0.802 | 0.984 / 0.802 | 0.989 / 0.802 |
  | `multi_small` | 0.948 / 0.733 | 0.953 / 0.718 | 0.965 / 0.708 |

  Ranking makes the sub-forest agree less with the full vote than the same number of unranked
  trees, and on two of the four datasets it is more accurate. These are two seeds per dataset,
  so differences of a few thousandths are within noise.
- `MarginEarlyStop.fit` takes 0.2–0.8 s for 501 trees.

Not run: the full default benchmark through `testing.py` (all 11 binary datasets, 3 seeds),
and the paper's own datasets (Avila, AI4I, Dry Bean), which are not in the project. The
paper's figure of about 53 of 100 trees for a 2 % accuracy loss was therefore not reproduced.

---

# Changes: GLEE method (COMET paper)

Adds the lazy ensemble evaluation rule from Basilico, Munson, Kolda, Dixon, Kegelmeyer,
*COMET: A Recipe for Learning and Using Large Ensembles on Massive Data* (ICDM 2011,
arXiv:1103.2068), sec. II-C. The paper calls it GLEE (Gaussian Lazy Ensemble Evaluation).

## What was added

New module [src/methods/glee.py](src/methods/glee.py), registered as `type = "glee"` in
[src/methods/registry.py](src/methods/registry.py) and added to [config.toml](config.toml)
with `pi = 0.98` next to `IB_pi98` and `HYPER_pi98`.

```
stop when  p̂ - ρ·δ > 0.5
δ = z_α · sqrt(p̂(1 - p̂) / n)
ρ = sqrt((m - n) / (m - 1))  if n > 0.05·m,  else 1
```

| Piece | What it does |
|---|---|
| `min_glosow(alfa)` | the paper's minimum number of votes before a stop: 15 / 30 / 45 for `α` = 1e-2 / 1e-3 / 1e-4 |
| `tablica_glee(T, alfa, min_votes, fpc, one_sided)` | threshold table `prog[t_2]` = fewest leader votes `t_1` at which the rule stops |
| `czy_stop_glee(votes, prog)` | vectorised stop check (two largest vote counts, one lookup) |
| `Glee(pi, min_votes, fpc, one_sided, name)` | the method, a `SequentialPruning` subclass; results are named `GLEE_pi98` etc. |

No interface changes: `Glee` only supplies the stopping rule to the existing loops.

## Implementation choices that go beyond the paper's text

- **Only the inference rule is implemented.** COMET's training side (MapReduce, IVoting
  forests) builds the ensemble; this project benchmarks inference on a fitted scikit-learn forest.
- **`pi` instead of `α`.** The constructor takes `pi = 1 - α` so that configs, method names and
  the `agree_full < pi` check in `testing.py` work the same as for IB pruning and HYPER.
- **Multiclass.** The paper only says the leader is treated as class 1 and the runner-up as
  class 0. Here `p̂ = t_1 / (t_1 + t_2)` and `n = t_1 + t_2`, with `m` still the full forest
  size. Votes for other classes are ignored, which makes the correction `ρ` slightly
  conservative (it treats them as trees not yet queried). For two classes this is exactly
  the paper's rule.
- **`min_votes`** counts `n = t_1 + t_2`. For `α` between the paper's three values the
  stricter (larger) minimum is used.
- **Table instead of evaluating the formula per vote**, as the paper also does. For a fixed
  `t_2` the lower bound grows with `t_1`, so one threshold per `t_2` is exact.
- **Tree order.** The paper draws trees at random without replacement. As for IB pruning and
  HYPER, trees are queried in the forest's own order, which is exchangeable for a random forest.
- **No "result already certain" shortcut.** The rule is the paper's formula only; it does not
  additionally stop when the remaining trees can no longer change the winner.
- `fpc = false` and `one_sided = false` expose the paper's G1, G2 and G2-FPC variants;
  the defaults are G1-FPC.

## Verification

Run with a temporary script (no test files were added to the repository):

- **Table = formula.** For `T` in {51, 100, 501}, `α` in {0.05, 0.02, 0.01, 0.001} and all
  four `fpc` / `one_sided` combinations, the table gives the same decision as a scalar
  evaluation of the formula in every vote state, and the rule is monotone in `t_1`.
- **Paper's simulation (sec. III)**: vote share `p ~ U[0, 1]`, Bernoulli votes.

  | m | α | rule | fraction of ensemble | relative error | disagreement with full vote |
  |---|---|---|---|---|---|
  | 501 | 0.02 | GLEE (G1-FPC) | 0.103 | 0.0074 | 0.0125 |
  | 501 | 0.02 | G1 | 0.128 | 0.0064 | 0.0095 |
  | 501 | 0.02 | G2-FPC | 0.120 | 0.0044 | 0.0076 |
  | 501 | 0.02 | IB pruning (`T501_L2_pi98`) | 0.092 | 0.0115 | 0.0167 |
  | 1000 | 0.01 | GLEE (G1-FPC) | 0.081 | 0.0051 | 0.0077 |
  | 1000 | 0.001 | GLEE (G1-FPC) | 0.130 | 0.0005 | 0.0008 |

  Relative error and disagreement stay below `α`, as in the paper's Fig. 1c.
- **Batch and online** give identical predictions and tree counts (2, 4 and 20 classes).
- **Forests** (501 trees, depth 5, seeds 1–2, batch, `pi = 0.98`):

  | dataset | classes | `GLEE_pi98` agree_full / trees | `IB_pi98` | `HYPER_pi98` |
  |---|---|---|---|---|
  | `binary_small` | 2 | 0.993–1.000 / 34–35 | 0.983–0.993 / 24–30 | 0.980–0.983 / 23–25 |
  | `hard_nonlinear` | 2 | 0.986–0.989 / 39–43 | 0.978–0.982 / 30–36 | 0.967–0.981 / 26–34 |
  | `multi_small` | 4 | 0.990–0.997 / 63–67 | no table | too many states |
  | `multi_many_classes` | 20 | 0.989–0.990 / 210 | no table | too many states |

  GLEE never dropped below `pi` here but queries more trees than IB pruning and HYPER at
  the same `pi`: it cannot stop before 15 votes, while IB stops after 5 unanimous ones.
- `Glee.fit` takes about 3 ms for 501 trees.

Not run: the full default benchmark through `testing.py` (all 11 binary datasets, 3 seeds).

---

# Changes: HYPER method

Adds the dynamic ensemble pruning method from Soto, Suárez, Martínez-Muñoz,
*An urn model for majority voting in classification ensembles* (NIPS 2016),
and removes the code duplication that adding it would otherwise have created.

## 1. New method: `hyper`

New module [src/methods/hyper.py](src/methods/hyper.py).

The paper models the forest, for one sample, as an urn of `T` marbles (trees) in `l` colours
(classes) with unknown composition `T = (T_1..T_l)`. Querying trees is drawing without
replacement, so after votes `t`:

```
P(T | t)  ∝  C(T_1, t_1) · … · C(T_l, t_l) · P(T)             (eq. 2)
P*(t, T)  =  sum of P(T | t) over compositions with the same winner as t   (eq. 3)
stop when P*(t, T) ≥ pi
```

With a uniform `P(T)` this is the existing IB pruning (SIBA). HYPER estimates `P(T)` from data.

| Piece | What it does |
|---|---|
| `glosy_oob(rf, X_train, n_prior)` | out-of-bag votes of the training samples (each sample is voted on only by trees that did not see it) |
| `prior_z_glosow(votes, T, smooth)` | non-parametric prior (sec. 2.2): votes rescaled to `T` trees, histogram of compositions, sliding-window smoothing of width 5 |
| `tablica_hyper(prior, pi)` | threshold table, one per leading class: `prog[c, votes of the other classes]` = fewest votes for `c` at which `P* ≥ pi` |
| `czy_stop_hyper(votes, prog)` | vectorised stop check |
| `Hyper(pi, n_prior, smooth, name)` | the method; `fit(rf, X_train)` builds prior and table, results are named `HYPER_pi98` etc. |
| `Hyper.expected_trees()` | the paper's Monte Carlo estimate of the mean number of queried trees, from the prior alone |

Registered as `type = "hyper"` in [src/methods/registry.py](src/methods/registry.py) and
added to [config.toml](config.toml) with `pi = 0.98` next to `IB_pi98`.

### Implementation choices that go beyond the paper's text

- **Table computation.** Instead of summing eq. 3 over all compositions for every vote state,
  the table comes from a backward recursion `f(t) = Σ_i f(t + e_i)` over vote counts, done
  layer by layer in NumPy. Cost: about 0.03 s for `T=501, l=2` and 7 s for `T=501, l=3`.
- **Table is not stored.** It depends on the data, so it is computed in `fit` for every forest.
- **Size limit.** More than 2,000,000 prior cells `(T+1)^(l-1)` raises `ValueError`, which
  `testing.py` already turns into "skip this method for this dataset". With 501 trees this
  means 2 or 3 classes.
- **`n_prior` (default 20000).** Out-of-bag votes are collected on a random subset of the
  training samples to keep `fit` cheap on large datasets. `n_prior` larger than the training
  set uses all samples.
- **Non-monotone `P*`.** The threshold is placed after the last state with `P* < pi`, so every
  stop satisfies `P* ≥ pi` even if the smoothed prior makes `P*` non-monotone.
- **Impossible states.** Vote states with zero probability under the prior never stop early,
  except when the remaining votes cannot change the winner.
- **Ties** in the full vote are resolved as `full_voting` resolves them (`argmax`, lower class
  index), not counted as a loss. IB pruning's tables count a tie as a loss.
- **Stop condition** is `P* ≥ pi` (the paper writes `>`), to match IB pruning.
- **Multiclass rounding.** Rescaled votes are rounded with the largest-remainder rule so they
  sum to exactly `T`.
- Bootstrap indices come from scikit-learn's private `rf._get_estimators_indices()` (lazy,
  low memory), falling back to the public `rf.estimators_samples_`.

## 2. Interface change: training data reaches `fit`

HYPER needs the forest's training data, which no method needed before.

- `InferenceMethod.fit(rf, X_train=None)` in [src/methods/base.py](src/methods/base.py).
- `methods_rf(rf, methods, X_train=None)` in
  [src/benchmarking/forest_methods.py](src/benchmarking/forest_methods.py) passes it to every method.
- [src/testing.py](src/testing.py) passes `X_train`.

Existing calls without `X_train` keep working; `Hyper` raises a clear error if it is missing.

## 3. Redundancy removed

| Before | After |
|---|---|
| `IBPruning` had its own `predict_batch` / `predict_one` loops; HYPER would have copied both | new `SequentialPruning` base class in `base.py` owns both loops; `IBPruning` and `Hyper` only supply `_stop_batch` / `_stop_one` |
| the `pi → "98"` formatting was written twice (table file name, method name) | one helper `pi_tag(pi)` in [src/generate_table_IB.py](src/generate_table_IB.py), also used for `HYPER_pi…` |
| three table loaders in `ib_pruning.py` (`_wczytaj_npz`, `wczytaj_plik_tablicy`, `tablica_dla`) with two copies of the "file missing" check | `_wczytaj_npz` + one `wczytaj_tablice(plik, podpowiedz)` |
| `IBPruning.from_npz(path)` duplicated `IBPruning(table=path)` and was unused | removed |
| `methods_rf.run` re-implemented the mode check | calls `check_modes` |
| `testing.py` rebuilt the reference-method names from `SklearnRF` / `FullVoting` | uses `benchmark.REF_RF` / `benchmark.REF_FULL` |

Left as is on purpose: `FullVoting` keeps its own loop. Routing it through `SequentialPruning`
would add per-tree indexing to the reference method and change its timings, which
`speedup_vs_full` depends on.

## 4. Documentation

- [README.md](README.md): HYPER section, config keys, project layout, note on `SequentialPruning`.
- [instrukcja.md](instrukcja.md): new chapter 2a on HYPER, updated flow diagram, config example
  and "adding a method" notes.

## 5. Verification

Run with temporary scripts (no test files were added to the repository):

- **Uniform prior = IB pruning.** `tablica_hyper` with a uniform prior gives the same stop
  decision as the stored IB tables in every state for `T51_L2_pi95` (1,325 states) and
  `T501_L2_pi98` (125,750 states). For `T501_L3_pi98` 1,647 of 576,000 sampled states differ,
  all of them states where HYPER stops and IB does not; they are borderline states where the
  tie convention above moves `P*` across 0.98 (checked: 0.9787 with ties as losses, 0.9800
  with `argmax` ties).
- **Brute force.** For `T=12, l=3` and a random sparse prior, all 363 vote states match a
  direct evaluation of eq. 3.
- **Out-of-bag votes** match a direct computation from `rf.estimators_samples_`.
- **Batch and online** give identical predictions and tree counts.
- **Benchmark** (`testing.py`, default config, `binary_small` and `hard_nonlinear`, 3 seeds, batch):

  | method | agree_full | trees_mean |
  |---|---|---|
  | `IB_pi98` | 0.9867 | 32.2 |
  | `HYPER_pi98` | 0.9817 | 29.2 |

  HYPER queries fewer trees and its agreement sits closer to `pi`, as in the paper. It is
  not a hard floor: `hard_nonlinear` seed 2 gave 0.967 for HYPER (IB: 0.978), so the final
  check in `testing.py` reports HYPER runs below `pi` more often than IB runs.

Not run: the full default benchmark over all 11 binary datasets, and any dataset with 3 classes
through `testing.py` (the 3-class path was exercised on a synthetic `make_classification` set
with 101 trees).
