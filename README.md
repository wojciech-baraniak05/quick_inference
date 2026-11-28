# quick_inference

Benchmarks fast inference methods for random forests against full-ensemble prediction.
The main method is **statistical instance-based (IB) pruning**
(Hernández-Lobato, Martínez-Muñoz, Suárez, *IEEE TPAMI* 31(2), 2009).
It queries trees one at a time and stops once the majority vote is settled
with probability ≥ `pi`. It is compared with scikit-learn's `RandomForestClassifier.predict`
and with plain majority voting over all trees.

A second early-stopping method, **HYPER** (Soto, Suárez, Martínez-Muñoz, *An urn model for
majority voting in classification ensembles*, NIPS 2016), uses the same stopping rule but
replaces IB pruning's uniform prior over vote outcomes with a prior estimated from the
forest's out-of-bag votes (see [HYPER](#hyper-data-dependent-prior)).

A third one, **GLEE** (Gaussian Lazy Ensemble Evaluation, from Basilico, Munson, Kolda,
Dixon, Kegelmeyer, *COMET: A Recipe for Learning and Using Large Ensembles on Massive Data*,
ICDM 2011), stops when a Gaussian confidence interval around the leading class's vote share
excludes 0.5 (see [GLEE](#glee-gaussian-confidence-interval)).

A fourth one, **margin-based early stopping** (Barbareschi, Emmanuele, *A Margin Based
Early-Stopping Approach for Random Forest Classifiers*, DSN-W 2025), ranks the trees offline
and then lets only the first `N*` of them vote, with `N*` derived from the forest's margin
(see [Margin-based early stopping](#margin-based-early-stopping)). Unlike the other three,
it queries the same number of trees for every sample.

On top of the four literature methods, the project's design document adds
(see [Own methods, regression and multi-class extensions](#own-methods-regression-and-multi-class-extensions)):

- an **own classification method** (`own`): HYPER with its out-of-bag prior mixed with a
  uniform prior, optionally combined with the GLEE rule;
- **regression variants** of IB pruning and GLEE (`ib_reg`, `glee_reg`) and an **own
  regression method** (`own_reg`), for `RandomForestRegressor` forests;
- a **pairwise multi-class rule** for IB pruning, HYPER and the own method
  (`multiclass = "pair"`), and a `shuffled` tree order;
- **calibration on a validation set** instead of out-of-bag data for HYPER, the own method
  and margin (`calib = "val"`, see [Validation set instead of out-of-bag](#validation-set-instead-of-out-of-bag)).

## How to run?

Requires Python 3.12 or newer (the pinned numpy and scipy do not support 3.11).
The pins were last tested on Python 3.15.

### Windows: one script

```bat
setup_windows.bat
```

The script:

1. creates a virtual environment in `.venv` (or reuses an existing one),
2. installs `requirements-dev.txt` (the runtime packages plus Jupyter, matplotlib and seaborn),
3. generates the synthetic datasets into `data/generated/`,
4. downloads the real datasets into `data/real_data/`.

Step 4 is skipped if the real datasets are already present.
Run `setup_windows.bat --force-download` to download them again.
SUSY is large, so the first download takes a while.

Then activate the environment:

```bat
.venv\Scripts\activate
```

### Manual (any OS)

1. Set up your venv:
   ```sh
   python -m venv .venv
   # Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
   ```
2. Install the requirements:
   ```sh
   pip install -r requirements.txt        # benchmark and dataset scripts only
   pip install -r requirements-dev.txt    # the above, plus "# %%" cells and tests
   ```
3. Generate and download the datasets:
   ```sh
   python src/data_generate/generate_datasets.py
   python src/data_generate/data_download_real.py
   ```

## Configuration

Settings live in [`config.toml`](config.toml) in the repository root (or in the file given by
the `QI_CONFIG` environment variable, see [Running the benchmark](#running-the-benchmark)).
[`src/config.py`](src/config.py) reads the file and exposes the values as module constants:

```python
from config import SEED, MODES, METHODS
```

| Section | Keys |
|---|---|
| top level | `seed`: random seed for synthetic dataset generation |
| `[benchmark]` | `task` (`classification` or `regression`, default `classification`), `datasets` (folders or files under `data/`), `drop_columns` (dataset columns that are not features), `out_file` (results `.parquet` under `data/`), `modes` (`batch`, `online`), `seeds`, `test_size`, `val_size` (share of the whole dataset held out of training for `calib = "val"`, default 0), `val_forest` (`separate` or `shared`, see below), `n_online`, `n_repeats`, `sklearn_soft_voting`, `save_proba` (default `true`) |
| `[forest]` | `n_trees`, `max_depth` (omit or `"none"` for unlimited depth) |
| `[forest.per_dataset.<name>]` | optional per-dataset override of `n_trees` and/or `max_depth`; `<name>` is the dataset file name without `.parquet`, missing keys fall back to `[forest]` |
| `[[methods]]` | one block per benchmarked method: `type` (classification: `full_voting`, `ib_pruning`, `hyper`, `glee`, `margin`, `own`; regression: `full_averaging`, `ib_reg`, `glee_reg`, `own_reg`), optional `name` and `enabled`, plus the method's parameters |

`task` selects the forest (`RandomForestClassifier` or `RandomForestRegressor`). Method
blocks that belong to the other task are skipped, so one file can hold both sets.

`sklearn_soft_voting = true` adds `rf_sklearn` to the benchmark. That is scikit-learn's
`rf.predict`, which averages tree probabilities (soft voting), and the results get the
`agree_rf` and `speedup_vs_rf` columns.
With `false`, the benchmark only runs methods that query individual trees (hard voting).

`save_proba = true` (classification) also stores, for both modes, each method's vote
distribution over the trees it queried (`y_proba`, `proba_classes`; `rf_sklearn`:
`rf.predict_proba`). It is used only for probability-based metrics (average precision in
`analysis/report.py`) and is computed in a separate pass after the timed runs, so `time_s`
covers hard predictions only. In `online` the second pass replays the first sample by
sample (`predict_proba_one`, with the random generator restored), so it covers the same
trees, also for random tree orders. It makes the results file several times larger; set `false`
to skip it.

An `ib_pruning` method takes `pi`, and its table `T{n_trees}_L{l}_pi{pi*100}.npz` is
picked to match each forest. You can give a specific file with `table` instead.
If no table exists for a dataset's number of classes, the method is skipped for that
dataset with a warning.
With `order = "random"` (and an optional `seed`) every sample queries the trees in its own
random permutation instead of the `rf.estimators_` order; the default name becomes
`IB_pi{pi*100}_rand`. Batch mode is noticeably slower in this setting, because samples that
query different trees cannot share one `predict` call.

A `hyper` method takes `pi` and optionally `n_prior` (number of training or validation
samples used for the votes, default 20000), `smooth` (prior smoothing window, default 5),
`smooth_mode` and `calib` (`oob` or `val`, see below). It needs no table file.
`smooth_mode = "mass"` is this project's own suggestion, not part of the paper: the authors'
smoothing (`"mean"`, the default) loses prior mass near unanimous votes, while `"mass"`
spreads every composition only over feasible neighbours and keeps all of it (default name
`HYPER_pi98_mass`). `prior_balance = "balanced"` (also an own suggestion, name
`HYPER_pi98_bal`) gives every leading class the same weight in the prior: HYPER's `pi` is an
average over samples, and on imbalanced data the plain prior lets it stop after one tree and
drop many of the full forest's minority predictions (see `agree_full_minclass`).

A `glee` method takes `pi` (the paper's `α` is `1 - pi`) and optionally `min_votes`
(trees queried before stopping; default 15, 30 or 45 depending on `α`, as in the paper),
`fpc` (finite population correction, default `true`), `one_sided` (default `true`) and
`interval` (`"wald"`, the paper's rule, or `"exact"`: a Clopper–Pearson interval, an own
suggestion named `GLEE_pi98_cp_rand`, which needs no minimum and stops unanimous votes
after 6 trees at `pi = 0.98`).
It needs no table file and no training data, and works for any number of classes.
Unlike the other methods, `glee` defaults to `order = "random"` with `seed = 0`: the paper's
rule samples trees at random without replacement for every sample, so the default name is
`GLEE_pi98_rand` (`order = "fixed"` gives `GLEE_pi98` and a faster batch mode).

A `margin` method takes `k` (default 0; larger = more trees) and optionally `ranking`
(`mean_d_m`, `accuracy` or `none`; default `mean_d_m`) and `n_calib` (number of training
samples used for calibration, default 20000) and `calib`. It needs no table file and
works for any number of classes. It has no `pi`: its results are named `MARGIN_k0`,
`MARGIN_k-0.5` etc.

An `own` method takes `pi`, `lam` (prior mixing weight, default 0.5), `glee`
(default `false`), `pi_glee`, `min_votes` and `interval` for the GLEE rule, and HYPER's
`n_prior`, `smooth`, `smooth_mode`, `prior_balance`, `multiclass` and `calib`.

The regression methods `ib_reg`, `glee_reg` and `own_reg` take `pi` and exactly one of
`delta` (tolerance in target units) and `delta_std` (tolerance in standard deviations of
`y_train`), plus `t_min` (`ib_reg`: 10, `glee_reg`: as GLEE's `min_votes`, `own_reg`: 2),
`calibrate` (`"oob"` by default, `"normal"` or `"none"`) and
`n_calib`; `glee_reg` also takes `fpc`, and `own_reg` takes `nu0` (prior strength:
`"auto"` by default, fitted by empirical Bayes, or a number) and `n_prior`.

Every early-stopping method (all except `full_*` and `margin`) takes `order`
(`fixed`, `shuffled` or `random`) and `seed`.

### Validation set instead of out-of-bag

`hyper`, `own` and `margin` calibrate in `fit` on the training data with out-of-bag votes by
default (`calib = "oob"`). With `calib = "val"` they calibrate on a validation set instead,
which every tree votes on. The method name gets a `_val` suffix (`HYPER_pi98_val`,
`MARGIN_k0_val`), so both versions can run side by side on the same forest.

The validation set comes from `benchmark.val_size`, a share of the **whole** dataset taken out
of the training part before the forest is trained, so the forest never sees it. With
`test_size = 0.3` and `val_size = 0.1` the validation methods' forest is trained on 60% of the
data; the test set is unchanged.

`benchmark.val_forest` decides which forest the other methods get:

- `"separate"` (default): two forests per seed. Out-of-bag and calibration-free methods get a
  forest trained on the whole training part (70%, `forest_data = "train"` in the results),
  `calib = "val"` methods get one trained without the validation set (60%,
  `forest_data = "train_no_val"`). Both strategies have the same data budget and the same test
  set, so the cost of holding data out is part of the comparison. `full_voting` and
  `rf_sklearn` run on both forests, so `agree_full` always refers to the method's own forest.
  Without any `calib = "val"` method only the first forest is trained.
- `"shared"`: one forest trained without the validation set for every method, which compares
  the calibrations alone on the same forest.

With `val_size = 0` (the default) methods with `calib = "val"` are skipped with a message. `own_reg` always uses out-of-bag data.

To add a setting, add the key to `config.toml` and expose it in `src/config.py`.

## Datasets

**Synthetic** (`src/data_generate/generate_datasets.py`, seeded by `seed`), saved as Parquet:

| Folder | Count | Variants |
|---|---|---|
| `data/generated/binary/` | 11 | small/large, imbalanced, rare event, noisy labels, hard non-linear, p > n, collinear/unscaled, outliers, many features |
| `data/generated/multiclass/` | 12 | the same variants, plus many classes (20) |
| `data/generated/regression/` | 9 | small/large, noisy, p > n, collinear, outliers, many features, non-linear (Friedman #1) |

**Real** (`src/data_generate/data_download_real.py`, downloaded from the UCI repository):

| File | Task | Source |
|---|---|---|
| `data/real_data/binary/susy.parquet` | binary | SUSY |
| `data/real_data/multiclass/shuttle.parquet` | multiclass | Statlog (Shuttle) |
| `data/real_data/regression/gas_turbine.parquet` | regression (target `NOX`; `year` and `CO` kept as extra columns) | Gas Turbine CO and NOx Emission |

Every file has feature columns `f0, f1, …` and a `target` column.

## IB pruning stop tables

IB pruning uses a precomputed table of stopping thresholds. The table depends only on
the number of trees `T`, the number of classes `l` and the confidence level `pi`.
Tables are stored in `data/tablice/` as `T{T}_L{l}_pi{pi*100}.npz`.
`T501_L2_pi98.npz`, `T501_L3_pi98.npz` and `T51_L2_pi95.npz` are already included.

To generate another table, run this from `src/`:

```python
from methods import generate_table
generate_table(T=501, l=2, pi=0.98)
```

`T` must equal the forest's `n_estimators` and `l` its number of classes.
Otherwise `IBPruning.fit` raises an error.

## HYPER: data-dependent prior

For one sample the forest is an urn of `T` marbles (trees) in `l` colours (classes) with
unknown composition; querying trees is drawing without replacement. Given the votes `t`
seen so far, the posterior of the composition `T` is `P(T|t) ∝ ∏ C(T_i, t_i) · P(T)`, and
voting stops when the posterior probability that the full forest elects the current leader
is ≥ `pi`. With a uniform `P(T)` this is exactly IB pruning; HYPER estimates `P(T)` instead:

1. `fit(rf, X_train)` collects the out-of-bag votes of the training samples (with
   `calib = "val"`: the votes of all trees on the validation set), rescales each to `T`
   trees and builds a histogram of compositions, smoothed with a window of 5;
2. a backward recursion over vote counts turns the prior into one threshold table per
   leading class (classes are no longer interchangeable);
3. prediction is the same sequential loop as IB pruning with a different table lookup.

The table is computed in `fit` (about 0.03 s for `T=501, l=2`, 7 s for `T=501, l=3`) and is
not stored. Forests with more than 2,000,000 prior cells `(T+1)^(l-1)` are rejected, so with
501 trees HYPER works for 2 and 3 classes. `Hyper.expected_trees()` gives the paper's
Monte Carlo estimate of the mean number of queried trees from the prior alone.

Because the prior is fitted to the data, HYPER's `agree_full` lands close to `pi` rather
than well above it, and individual runs can fall slightly below `pi`.

## GLEE: Gaussian confidence interval

The lazy-evaluation rule of the COMET paper (sec. II-C). Each tree's vote is a Bernoulli
variable, so after `n` votes the leader's vote share `p̂` is roughly Gaussian. Voting stops
when the lower bound of a one-sided `1 - α` confidence interval is above 0.5:

```
p̂ - ρ·δ > 0.5      δ = z_α · sqrt(p̂(1 - p̂) / n)
ρ = sqrt((m - n) / (m - 1))  if n > 0.05·m,  else 1      (finite population correction)
```

with `m` the number of trees and `α = 1 - pi`. No stop is allowed before `min_votes` trees
have voted, because the Gaussian approximation is poor for small `n`. With more than two
classes the leader is treated as class 1 and the runner-up as class 0 (`p̂ = t₁ / (t₁ + t₂)`,
`n = t₁ + t₂` in the interval), as the paper suggests; the minimum counts all queried trees.

`Glee.fit` turns the rule into a threshold table `threshold[t₂]` = fewest leader votes that stop
(a few milliseconds for 501 trees), so prediction is the same loop and lookup as IB pruning.
The table depends only on `T` and the parameters: no file, no training data, no limit on the
number of classes. `fpc = false` and `one_sided = false` give the paper's G1, G2 and G2-FPC
variants; the defaults are G1-FPC, which the paper calls GLEE.

Only this rule is taken from COMET. Its training side (MapReduce, IVoting forests) builds the
ensemble and is outside the scope of inference on a fitted forest.

## Margin-based early stopping

The method of Barbareschi and Emmanuele (DSN-W 2025). The margin of a sample is
`M = (v_c - v_c*) / N`: votes for the true class minus votes for the best other class, over
the number of trees. It is positive for correctly classified samples.

Offline, `fit(rf, X_train, y_train)`:

1. ranks the trees. The default `mean_d_m` is the MeanD-M criterion the paper uses: a tree's
   score is the mean drop of the margin when that tree is removed from the forest.
   `accuracy` ranks by single-tree accuracy and `none` keeps the forest's order;
2. computes the mean `mu` and standard deviation `sigma` of the margin over the correctly
   classified calibration samples and sets

   ```
   N* = N · (mu + k · sigma)        rounded up, kept within [1, N]
   ```

At prediction time every sample is voted on by the first `N*` trees of the ranking, so
`trees_mean = trees_median = trees_max = N*`. `set_k(k)` changes `k` after `fit` without
recalibrating (the paper's on-board tuning of `k`; the tuning policy itself is not specified
in the paper and is not implemented).

The paper calibrates on half of the test set. Here the calibration set is the training data
with out-of-bag votes (each sample is voted on only by trees that did not see it), so the
whole test set is left for measurement, as for the other methods. This needs a forest
trained with `bootstrap=True`. With `calib = "val"` the calibration set is a validation set
held out of the training data, closer to the paper: all trees vote and the margin is
divided by `T`.

There is no confidence level: `k` trades trees for agreement directly, and `agree_full` is
not checked against a `pi`. Because `N*` grows with the mean margin, the method keeps *more*
trees on easy datasets (large margins) than on hard ones.

## Own methods, regression and multi-class extensions

These come from the project's design document rather than from a single paper. Details:
[`instrukcja.md`](instrukcja.md) sections 2d–2f and [`implementacja.md`](implementacja.md)
chapters 3.5–3.6, 11 and 12 (both in Polish).

**Own classification method (`own`).** HYPER with the prior
`λ · P_OOB + (1 − λ) · P_uniform`. `lam = 1` is HYPER, `lam = 0` is IB pruning, and values
in between trade HYPER's speed for IB pruning's caution when the out-of-bag prior is
unreliable. With `glee = true` voting stops as soon as either the HYPER rule or the GLEE
rule allows it; the two tables are merged in `fit`, so prediction costs the same.

**Regression (`task = "regression"`).** The forest predicts the mean of the tree outputs.
Trees are queried in turn and voting stops when, with confidence `pi`, the full-forest mean
is within `delta` of the running mean: `c[t] · s_t ≤ delta`, where `s_t` is the standard
deviation of the outputs seen so far and `c[t]` is a multiplier computed once in `fit`:

| Type | `c[t]` |
|---|---|
| `ib_reg` | Student-t quantile with `t − 1` degrees of freedom times `sqrt((T − t) / (T·t))` |
| `glee_reg` | normal quantile times the finite population correction over `sqrt(t)` |
| `own_reg` | as `ib_reg` with `nu0 + t − 1` degrees of freedom, and `s_t` replaced by a spread that blends in a prior variance |

`own_reg` treats a prior variance of tree outputs as `nu0` extra observations. With
`nu0 = "auto"` (the default) `nu0` and the prior variance are fitted by empirical Bayes
(as in limma) to the per-sample variances of out-of-bag tree outputs; with a number, the
prior variance is their median, and `nu0 = 0` is `ib_reg`. The reference method is
`full_averaging` (the mean of all trees), and `agree_full` is the share of samples whose
prediction is within the method's `delta` of it.

The rule is checked after every tree, so a sample stops at the first `t` whose spread is
small by chance, and an interval valid at a fixed `t` errs more often at the stopping time.
`fit` therefore computes `c[t]` for a level `pi_adj ≥ pi` chosen by simulation so that the
error at the stopping time is at most `1 − pi`. With `calibrate = "oob"` (the default) the
simulated tree outputs are resampled from the out-of-bag outputs of training samples, so
they keep the real skew and heavy tails; `"normal"` simulates normal outputs and needs no
data, and `"none"` uses `pi` directly. `ib_reg` and `glee_reg` take the worst case over the
scale of the outputs, `own_reg` the average over training samples. `pi` is still not a
strict guarantee: check `agree_full` in the results.

**Pairwise multi-class rule (`multiclass = "pair"`).** IB pruning, HYPER and `own` can test
the stopping condition on the leader and the runner-up only, using binary tables. This
works for any number of classes (the default `"full"` tables are limited to 2–3 classes at
501 trees) but ignores the chance that a third class wins, so `agree_full` has to be
checked. GLEE has always worked this way.

**Tree order.** `order = "shuffled"` draws one random permutation of the forest in `fit`
(with `seed`) and uses it for every sample, at no prediction cost.

## Running the benchmark

[`src/testing.py`](src/testing.py) reads everything from `config.toml`.
For every dataset in `benchmark.datasets` and every seed in `benchmark.seeds`, it trains a forest
(`[forest]`) and runs the selected methods (`sklearn_soft_voting` and `[[methods]]`) in the
selected `modes`:

- **batch**: the whole test set at once;
- **online**: the first `n_online` samples, predicted one by one.

The default config compares `rf_sklearn`, `full_voting`, `IB_pi98`, `HYPER_pi98`, `GLEE_pi98_rand`, `MARGIN_k0` and `OWN_lam0.5_pi98` on the binary synthetic
datasets (501 trees, depth 5, seeds 1–3). It also holds the regression blocks; to run them,
set `task = "regression"`, point `datasets` at `generated/regression` and change `out_file`.

Run it from `src/`:

```sh
cd src
python testing.py
```

You can also run its `# %%` cells interactively in VS Code.

To use another settings file, pass it as an argument (or set the `QI_CONFIG` environment
variable, which also works for the `# %%` cells; a relative path is tried against the current
directory, then the repository root). [`configs/classification_all.toml`](configs/classification_all.toml)
is the full classification run: every classification method and variant (`rf_sklearn`,
`full_voting`, IB pruning full / pair / random order, HYPER full / pair / validation, GLEE,
margin out-of-bag / validation, own method plain / GLEE / pair) on all binary and multiclass
synthetic datasets, 10 seeds, `val_size = 0.1`, and unlimited-depth trees for the two
`*_multi_features` datasets. The `full` IB, HYPER and own variants are skipped with a message
on datasets with more than 3 classes; the `_pair` variants cover those.

```sh
cd src
python testing.py ../configs/classification_all.toml
python analysis/summary.py data/results/classification_all.parquet
```

Results go to one Parquet file, `data/<benchmark.out_file>`, with one row per (run, mode,
method): the run's settings (`dataset`, `seed`, `n_trees`, `max_depth`, ...), the method's
`pi` / `delta`, `time_s`, and the raw per-sample arrays `y_true`, `y_pred`, `n_used`. Each
(dataset, seed) run is added as soon as it finishes, so an interrupted benchmark keeps what it
has computed. A row replaces a stored row with the same settings, mode and method; runs with
other settings are added next to it. After a run the forest and the data are released
(`Benchmark.release()`); only the predictions and timings stay in memory.

The benchmark computes no metrics: `testing.py` only prints progress. Metrics are computed
from the file by `analysis/`, so a fixed or new metric covers old runs too. From the repository root:

```sh
python analysis/summary.py          # means over seeds per dataset and method, agree_full vs pi check
python analysis/summary.py data/results/regression.parquet 0.98 0.99   # cost at these agree_full levels
```

Methods give different guarantees for the same `pi` (and `k` in `margin` is not tied to
`pi` at all), so the summary also compares them at equal agreement: each method run with
several `pi` (or `k`) values gives a cost vs `agree_full` curve, and `analysis/tradeoff.py`
reads off the share of trees and the time per sample needed to reach the target agreement
(by default each `pi` in the file).

```python
import sys; sys.path.insert(0, "analysis")          # from the repository root
from metrics import compute_metrics
m = compute_metrics(pd.read_parquet("data/results/binary.parquet"))   # one row per run, mode, method
```

Reported per method: accuracy, macro precision/recall/F1, agreement with sklearn and with
full voting (`agree_rf`, `agree_full`), prediction time, speed-up, and trees queried per sample
(`trees_mean`, `trees_median`, `trees_max`, `trees_frac`).
The `*_rf` and `*_full` columns appear only when `rf_sklearn` and `full_voting` are in the benchmark.
For regression the quality columns are `mae`, `rmse` and `r2`, the full-forest reference is
`full_averaging`, and `mad_*` / `maxdiff_*` give the mean and largest absolute difference
from the reference.

All analysis of the results lives in `analysis/` at the repository root, one `# %%`-cell
script per task; for now `analysis/binary.py`. It covers
quality (accuracy, balanced accuracy, minority-class precision/recall/F1, macro F1, MCC),
cost (trees per sample, also per class), agreement with `full_voting` (overall, class-balanced,
on the minority class), speed (median ± std, batch and online) and equivalence tests against
`full_voting` (binomial `agree >= pi`, McNemar, TOST ±0.5 pp, Friedman + Nemenyi, Wilcoxon).
By default it reads `data/results/binary_test.parquet`, a quick-analysis file it builds from
`classification_all.parquet` (binary datasets, seeds 1-3); set `RESULTS_FILE = FULL_FILE`
for the full file. Run it cell by cell in VS Code, or from the repository root:

```sh
python analysis/binary.py
```

`analysis/report.py` produces the comparison required by the requirements document
(WF-05 to WF-07) for binary, multiclass and regression results at once, and writes the
summary tables to `data/results/report/` (CSV, Markdown and LaTeX, plus `report.md` with
everything and critical-difference diagrams):

- quality: accuracy, balanced accuracy, precision, recall, F-score, average precision
  (binary: minority class, multiclass: macro; AP from the stored vote distributions,
  `save_proba`, or from hard predictions for older files), regression MSE, MAE, R²;
- cost and fidelity: median and spread of time, ms per sample (online = single-sample
  prediction), mean trees, speedup vs the full ensemble and vs `rf.predict`, agreement with
  the full ensemble (regression: relative error <= `--eps`), NF-03 overhead;
- tests (`--alpha`): McNemar method vs full ensemble on every classification dataset,
  Wilcoxon for all method pairs, Friedman + Nemenyi for all methods, separately for
  classification and regression, on speedup and agreement, Holm for pairwise p-values;
  with `--target`, thresholds of each method family (several `pi` / `k`) are first
  calibrated to that agreement on a validation part of the test set (`--val-frac`).

```sh
python analysis/report.py data/results/classification_all.parquet data/results/regression.parquet --target 0.98
```

### Adding an inference method

The code is type-annotated and keeps docstrings short; the reasoning behind each module is in
[`implementacja.md`](implementacja.md) (in Polish).

Create a module in [`src/methods/`](src/methods/) with a subclass of `InferenceMethod`
(from `methods/base.py`) and implement:

- `predict_batch(X) -> (y_pred, n_used)`
- `predict_one(x) -> (y, n_used)`

After `fit`, `self.trees` is a list of `FastTree` objects (from `methods/base.py`), not
scikit-learn estimators. `tree.predict(X)` returns class indices and skips scikit-learn's
per-call input validation, so call `X = self._X32(X)` once at the start of a prediction
(it converts to `float32` and checks the shape) and pass that `X` to the trees.

An early-stopping method only needs a stopping rule: subclass `SequentialPruning` and
implement `_stop_batch(votes) -> bool mask` (the query loops are shared by IB pruning, HYPER and GLEE).
A method that votes with a fixed list of trees subclasses `FixedVoting` and sets `self.voters`
in `fit` (the voting loops are shared by `full_voting` and the margin method).

Here `n_used` is the number of trees queried. To make the method selectable in `config.toml`,
add it to `METHOD_TYPES` in [`src/methods/registry.py`](src/methods/registry.py):

```python
METHOD_TYPES = {..., "my_method": MyMethod}
```

```toml
[[methods]]
type = "my_method"
some_param = 3        # passed to MyMethod(some_param=3)
```

Without the config, you can also use the method directly:

```python
from benchmarking import ForestMethods
m = ForestMethods(rf)              # includes rf_sklearn and full_voting
                                # pass X_train=..., y_train=... for methods that need training
                                # data (hyper: X_train, margin: both), and X_val=..., y_val=...
                                # for methods with calib="val"
m.add_method(MyMethod())
```

## Project layout

```
instrukcja.md                what the project and the methods do, data and result formats (Polish)
implementacja.md             code-level notes: table conventions, derivations, non-obvious spots (Polish)
config.toml                  project settings (datasets, benchmark, forest, methods)
setup_windows.bat            venv + requirements + datasets
requirements.txt             runtime packages
requirements-dev.txt         runtime + # %% cells, plots, tests
data/
  generated/                 synthetic datasets (generated, git-ignored)
  real_data/                 UCI datasets (downloaded, git-ignored)
  tablice/                   IB pruning stop tables
  results/                   benchmark output (git-ignored)
analysis/                    all analysis of the results (run from the repository root)
  paths.py                   repository root, puts src/ on sys.path
  metrics.py                 metrics from the results file (compute_metrics)
  summary.py                 python analysis/summary.py: tables and the agree_full vs pi check
  tradeoff.py                cost of each method family at equal agree_full (over several pi / k)
  binary.py                  binary classification: quality, cost, agreement, speed, tests
  report.py                  requirements report (WF-05..WF-07), summary tables to data/results/report/
  evaluation.py              metrics per run, regression agreement, threshold calibration
  stat_tests.py              McNemar, Wilcoxon pairs, Friedman + Nemenyi, Holm
src/
  config.py                  reads config.toml
  data_paths.py              data directories (data/generated, real_data, results, tablice)
  methods/                   inference methods, one module each
    base.py                  InferenceMethod interface, FastTree (tree evaluation without
                             scikit-learn's per-call validation), FixedVoting (fixed tree
                             list), SequentialPruning (per-sample early-stopping loop)
    voting.py                rf_sklearn (soft voting), full_voting (hard voting)
    ib_pruning.py            IB pruning (uniform prior, table from file)
    hyper.py                 HYPER (out-of-bag prior, table computed in fit)
    glee.py                  GLEE (Gaussian confidence interval, from the COMET paper)
    margin.py                margin-based early stopping (tree ranking + N* from the margin)
    regression.py            regression: rf_sklearn, full_averaging, multipliers, the shared
                             early-stopping loop, ib_reg and glee_reg
    calibration.py           regression: calibration of the level pi_adj (simulated tree paths)
    own.py                   own method for classification: own
    own_regression.py        own method for regression: own_reg
    oob.py                   out-of-bag predictions on the training data (used by hyper, margin, own)
    validation.py            the same on a validation set (calib="val" in hyper, margin, own)
    registry.py              builds methods from [[methods]] in config.toml
  benchmarking/              benchmark machinery, independent of config.toml
    modes.py                 batch / online scenarios
    forest_methods.py        ForestMethods: methods fitted to one forest
    benchmark.py             Benchmark: one forest, one test set (raw predictions, tree counts, times)
    storage.py               the results file: one Parquet table, store_runs
    suite.py                 BenchmarkSuite: adds each run to the results file
    data.py                  dataset loading, forest training
  testing.py                 benchmark run driven by config.toml
  data_generate/
    generate_datasets.py     synthetic dataset generation
    data_download_real.py    real dataset download
```
