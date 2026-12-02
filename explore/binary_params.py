# %%
"""Które parametry metod z data/results/binary_params.parquet coś zmieniają i jak wyglądają
niezgodności z pełnym lasem.

Uruchomienie: python explore/binary_params.py z dowolnego katalogu albo komórkami w Interactive
Window (inny katalog z wynikami: zmienna RESULTS_DIR). Wykresy trafiają do explore/.
"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def find_root():
    """Katalog repozytorium: w górę od skryptu, a w Interactive Window (bez __file__)
    od katalogu roboczego."""
    start = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd().resolve()
    for p in (start, *start.parents):
        if (p / "src" / "data_paths.py").exists():
            return p
    raise FileNotFoundError(f"nie znaleziono katalogu repozytorium (z src/data_paths.py) nad {start}")


ROOT = find_root()
RESULTS = Path(os.environ.get("RESULTS_DIR", ROOT / "data" / "results"))
OUT = ROOT / "explore"

# konfiguracje *_val uczą się na train_no_val, więc pełny las musi mieć to samo forest_data
KEY = ["dataset", "seed", "forest_data"]
MARGIN_EDGES = [0.1, 0.2, 0.4, 0.6, 0.8]
MARGIN_BINS = ["0-.1", ".1-.2", ".2-.4", ".4-.6", ".6-.8", ".8-1"]
FOCUS = ["HYPER_pi98", "HYPER_pi98_val", "MARGINPI_pi98_norank", "MARGINPI_pi98_val",
         "OWN_lam0.5_pi98", "IB_pi98", "GLEE_pi98", "GLEE_pi98_mv5", "GLEE_pi98_soft",
         "MARGIN_k0", "MARGINWC_k2_norm", "MARGINPI_pi98", "HYPER_pi98_bal"]
TREE_LINES = ["GLEE_pi98", "IB_pi98", "OWN_lam0.5_pi98", "HYPER_pi98",
              "MARGINPI_pi98_norank", "MARGIN_k0"]
PANELS = {"glee": ["glee"], "hyper": ["hyper"], "own": ["own"],
          "rodzina margin": ["margin", "margin_pi", "margin_wc"]}
ORDER_MARKERS = {"fixed": "o", "random": "^", "shuffled": "s", "none": "o"}
RED, BLUE, GRAY = "#e34948", "#2a78d6", "#b4b2a9"

pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)

# %% Wczytanie (tylko batch: tryb online ma 500 próbek, za mało do porównań)
COLUMNS = ["dataset", "seed", "method", "method_type", "params", "forest_data", "T",
           "y_true", "y_pred", "y_proba", "proba_classes", "n_used"]
df = pd.read_parquet(RESULTS / "binary_params.parquet", columns=COLUMNS,
                     filters=[("mode", "==", "batch")]).reset_index(drop=True)
full = df[df.method_type == "full_voting"].drop_duplicates(KEY).set_index(KEY)
print(f"{len(df)} przebiegów batch, {df.method.nunique()} konfiguracji, "
      f"zbiory: {sorted(df.dataset.unique())}")


# %% Porównanie każdego przebiegu z pełnym lasem
def mean_or_nan(x):
    return x.mean() if x.size else np.nan


def compare_with_full(r):
    f = full.loc[tuple(r[KEY])]
    y, pred = np.asarray(r.y_true), np.asarray(r.y_pred)
    used = np.asarray(r.n_used) / r["T"]
    pred_full = np.asarray(f.y_pred)
    p1_full = np.asarray(f.y_proba).reshape(len(y), -1)[:, list(f.proba_classes).index(1)]
    margin = np.abs(2 * p1_full - 1)

    dis = pred != pred_full
    lost = (pred_full == 1) & (pred == 0)
    gained = (pred_full == 0) & (pred == 1)
    pos, neg = y == 1, y == 0
    stats = dict(
        disagree=dis.mean(), trees=used.mean(),
        acc=(pred == y).mean(), acc_full=(pred_full == y).mean(),
        dis_full1=mean_or_nan(dis[pred_full == 1]), dis_full0=mean_or_nan(dis[pred_full == 0]),
        n_dis=dis.sum(), config_right=(pred == y)[dis].sum(),
        pos=pos.sum(), tp=((pred == 1) & pos).sum(), fp=((pred == 1) & neg).sum(),
        lost_tp=(lost & pos).sum(), lost_fp=(lost & neg).sum(),
        gained_tp=(gained & pos).sum(), gained_fp=(gained & neg).sum())

    b = np.digitize(margin, MARGIN_EDGES)
    n_bins = len(MARGIN_BINS)
    by_bin = pd.DataFrame({"method": r.method, "dataset": r.dataset, "bin": MARGIN_BINS,
                           "n": np.bincount(b, minlength=n_bins),
                           "n_dis": np.bincount(b, weights=dis, minlength=n_bins),
                           "trees_sum": np.bincount(b, weights=used, minlength=n_bins)})
    return stats, by_bin


results = [compare_with_full(r) for _, r in df.iterrows()]
runs = pd.concat([df[["dataset", "seed", "method", "method_type", "forest_data", "params"]],
                  pd.DataFrame([stats for stats, _ in results])], axis=1)
bins = pd.concat([by_bin for _, by_bin in results], ignore_index=True)
del df, results

is_full = runs.method_type == "full_voting"
full_runs, runs = runs[is_full], runs[~is_full].reset_index(drop=True)
assert (full_runs.disagree == 0).all() and np.allclose(full_runs.trees, 1)
runs["acc_gap"] = runs.acc - runs.acc_full

# %% Parametry i konfiguracja domyślna każdego typu metody
params = pd.json_normalize(runs.params.map(json.loads)).drop(columns="seed", errors="ignore")
params = params.map(lambda v: "none" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
PARAMS = list(params.columns)
runs = pd.concat([runs, params], axis=1)


def varied(g):
    return [p for p in PARAMS if g[p].nunique() > 1]


def default_config(g):
    """Konfiguracja z najczęstszą wartością każdego parametru, a gdy takiej nie ma
    (margin_wc), ta o najkrótszej nazwie."""
    vary = varied(g)
    match = g[(g[vary] == g[vary].mode().iloc[0]).all(axis=1)]
    return (match if len(match) else g).sort_values("method", key=lambda s: s.str.len()).iloc[0]


defaults = {mt: default_config(g) for mt, g in runs.groupby("method_type")}
print("\nkonfiguracje domyślne:", {mt: d.method for mt, d in defaults.items()})

# %% Efekt zmiany jednego parametru: pary przebiegów różniące się tylko nim
METRICS = ["trees", "disagree", "acc_gap"]


def param_effects(method_type, g):
    vary = varied(g)
    for p in vary:
        ref = defaults[method_type][p]
        wide = g.pivot_table(index=["dataset", "seed", *(c for c in vary if c != p)],
                             columns=p, values=METRICS)
        for v in g[p].unique():
            if v == ref:
                continue
            diff = (wide.xs(v, axis=1, level=1) - wide.xs(ref, axis=1, level=1)).dropna()
            if diff.empty:
                continue
            yield dict(method_type=method_type, param=p, change=f"{ref} -> {v}", pairs=len(diff),
                       **{f"d_{m}_pp": 100 * diff[m].mean() for m in METRICS},
                       **{f"same_sign_{m}": max((diff[m] > 0).mean(), (diff[m] < 0).mean())
                          for m in ["trees", "disagree"]})


effects = pd.DataFrame([e for mt, g in runs.groupby("method_type") for e in param_effects(mt, g)])

# szum = efekt kolejności drzew; zmiana się liczy, gdy przekracza 2x szum
# i idzie w tę samą stronę w co najmniej 75% par
noise = effects.loc[effects.param == "order", ["d_trees_pp", "d_disagree_pp"]].abs().max()


def beats_noise(m):
    return (effects[f"d_{m}_pp"].abs() > 2 * noise[f"d_{m}_pp"]) & (effects[f"same_sign_{m}"] >= 0.75)


effects["differs"] = beats_noise("trees") | beats_noise("disagree")
size = effects[["d_trees_pp", "d_disagree_pp"]].abs().max(axis=1)

print(f"\npoziom szumu (order): drzewa {noise.d_trees_pp:.2f} pp, niezgodność {noise.d_disagree_pp:.2f} pp")
print("\nEfekt zmiany jednego parametru (pp = punkty procentowe, średnia po parach):")
print(effects.assign(size=size).sort_values(["method_type", "size"], ascending=[True, False])
      .drop(columns="size").round(2).to_string(index=False))

# %% Wykres 1: użyte drzewa vs niezgodność, punkt = konfiguracja
cfg = runs.groupby(["method_type", "method"], as_index=False).agg(
    trees=("trees", "mean"), disagree=("disagree", "mean"), **{p: (p, "first") for p in PARAMS})


def change_label(row):
    d = defaults[row.method_type]
    label = ", ".join(f"{p}={row[p]}" for p in PARAMS if p != "order" and row[p] != d[p]) or "domyślna"
    return f"{row.method_type}: {label}" if row.method_type.startswith("margin") else label


def plot_config_map(ax, sub, title, annotate):
    changed = [lab for lab in sub.label.unique() if not lab.endswith("domyślna")]
    colors = {lab: f"C{i % 10}" for i, lab in enumerate(changed)}
    for lab, g in sub.groupby("label", sort=False):
        for j, (order, h) in enumerate(g.groupby("order")):
            ax.scatter(100 * h.trees, 100 * h.disagree, color=colors.get(lab, "0.35"),
                       marker=ORDER_MARKERS[order], s=50 if lab in colors else 80,
                       edgecolor="white", linewidth=0.6, label=None if j else lab, zorder=3)
    if annotate:
        for r in sub.itertuples():
            ax.annotate(r.method, (100 * r.trees, 100 * r.disagree), fontsize=7,
                        xytext=(4, 3), textcoords="offset points")
    ax.set(title=title, xlabel="użyte drzewa (% z 501)", ylabel="niezgodność z pełnym lasem (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")


cfg["label"] = cfg.apply(change_label, axis=1)
fig, axes = plt.subplots(2, 2, figsize=(14, 10.5))
for ax, (title, types) in zip(axes.flat, PANELS.items()):
    plot_config_map(ax, cfg[cfg.method_type.isin(types)], title, annotate=title == "rodzina margin")
fig.suptitle("binary_params, batch, średnia z 3 zbiorów x 3 seedy; kształt = order: "
             "o fixed, ^ random, kwadrat shuffled. Punkty na szarej konfiguracji domyślnej = brak efektu.",
             fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "binary_params_effects.png", dpi=130)

# %% Niezgodności z pełnym lasem dla wybranych konfiguracji
focus = runs[runs.method.isin(FOCUS)]
table = focus.groupby(["dataset", "method"]).agg(
    disagree=("disagree", "mean"), dis_when_full_says_1=("dis_full1", "mean"),
    dis_when_full_says_0=("dis_full0", "mean"), n_dis=("n_dis", "sum"),
    config_right=("config_right", "sum"), tp=("tp", "sum"), pos=("pos", "sum"))
table = table.assign(config_right_share=table.config_right / table.n_dis, recall_1=table.tp / table.pos)
table = table.drop(columns=["config_right", "tp", "pos"])
shares = table.columns.drop("n_dis")
table[shares] *= 100
print("\nNiezgodności z pełnym lasem w % (config_right_share = konfiguracja trafia y_true):")
print(table.round(2).to_string())


# %% Wykres 2: gdzie są niezgodności, klasa mniejszościowa i prawdziwe etykiety
def plot_margin_bins(ax, counts, title):
    counts = counts.reindex(MARGIN_BINS)
    x = np.arange(len(MARGIN_BINS))
    ax.bar(x - 0.2, 100 * counts.n / counts.n.sum(), 0.4, color=GRAY, label="udział próbek")
    ax.bar(x + 0.2, 100 * counts.n_dis / counts.n_dis.sum(), 0.4, color=BLUE, label="udział niezgodności")
    ax.set(title=title, xticks=x, xticklabels=MARGIN_BINS, ylim=(0, 100),
           xlabel="margines pełnego lasu |2p1-1|")
    ax.grid(axis="y", alpha=0.3)


def stack_barh(ax, y, series, side):
    end = np.zeros(len(y))
    for values, color in series:
        values = np.asarray(values)
        ax.barh(y, side * values, left=side * end, color=color, height=0.6)
        end = end + values
    return end


def diverging_barh(ax, labels, left, right, title, notes=()):
    """left idzie w lewo, right w prawo; obie to listy par (wartości, kolor) układanych w stos.
    notes to podpisy na prawym końcu słupków."""
    y = np.arange(len(labels))
    stack_barh(ax, y, left, side=-1)
    end = stack_barh(ax, y, right, side=1)
    for i, note in enumerate(notes):
        ax.annotate(note, (end[i], i), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="0.3", linewidth=0.8)
    ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):g}")
    ax.set(title=title, xlabel="liczba próbek (3 seedy)")
    ax.grid(axis="x", alpha=0.3)


def plot_trees_by_margin(ax, counts):
    for m in TREE_LINES:
        s = counts.loc[m].reindex(MARGIN_BINS)
        ax.plot(MARGIN_BINS, 100 * s.trees_sum / s.n, marker="o", label=m)
    ax.set(yscale="log", title="imbalanced: użyte drzewa według marginesu pełnego lasu",
           xlabel="margines pełnego lasu |2p1-1| (0 = remis)", ylabel="użyte drzewa (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)


COUNTS = ["tp", "fp", "pos", "lost_tp", "lost_fp", "gained_tp", "gained_fp"]
imb = focus[focus.dataset == "imbalanced"].groupby("method")[COUNTS].sum().loc[FOCUS]
full_imb = full_runs[(full_runs.dataset == "imbalanced") & (full_runs.forest_data == "train")]
full_imb = full_imb[["tp", "fp", "pos"]].sum()

fig = plt.figure(figsize=(16, 16))
grid = fig.add_gridspec(3, 6)

pooled = bins[bins.method.isin(FOCUS)].groupby(["dataset", "bin"])[["n", "n_dis"]].sum()
for k, ds in enumerate(sorted(bins.dataset.unique())):
    ax = fig.add_subplot(grid[0, 2 * k:2 * k + 2])
    plot_margin_bins(ax, pooled.loc[ds], ds)
    if k == 0:
        ax.set_ylabel("%")
        ax.legend(fontsize=8)

diverging_barh(
    fig.add_subplot(grid[1, 0:3]), FOCUS,
    left=[(imb.lost_tp + imb.lost_fp, RED)], right=[(imb.gained_tp + imb.gained_fp, BLUE)],
    title="imbalanced: klasa 1 utracona (czerwone) / zyskana (niebieskie) wobec pełnego lasu\n"
          f"etykieta = recall klasy 1 (pełny las {100 * full_imb.tp / full_imb.pos:.1f}%)",
    notes=[f"{100 * r:.1f}%" for r in imb.tp / imb.pos])

tp = np.r_[full_imb.tp, imb.tp]
fp = np.r_[full_imb.fp, imb.fp]
ax = fig.add_subplot(grid[1, 3:6])
diverging_barh(
    ax, ["pełny las (odniesienie)", *FOCUS], left=[(fp, RED)], right=[(tp, BLUE)],
    title="imbalanced wobec y_true: FP (czerwone) / TP (niebieskie)\n"
          f"etykieta = recall / precision, {full_imb.pos} prawdziwych 1",
    notes=[f"{100 * t / full_imb.pos:.1f}% / {100 * t / max(t + f, 1):.0f}%" for t, f in zip(tp, fp)])
ax.axvline(full_imb.tp, color="0.3", linestyle="--", linewidth=0.8)

diverging_barh(
    fig.add_subplot(grid[2, 0:3]), FOCUS,
    left=[(imb.lost_tp, RED), (imb.lost_fp, BLUE)], right=[(imb.gained_tp, BLUE), (imb.gained_fp, RED)],
    title="imbalanced: zmiany wobec pełnego lasu według y_true\n"
          "lewo = utracone, prawo = zyskane; niebieskie = w stronę prawdy, czerwone = od prawdy")

trees = bins[(bins.dataset == "imbalanced") & bins.method.isin(TREE_LINES)]
plot_trees_by_margin(fig.add_subplot(grid[2, 3:6]),
                     trees.groupby(["method", "bin"])[["trees_sum", "n"]].sum())

fig.tight_layout()
fig.savefig(OUT / "binary_params_disagreements.png", dpi=130)
print(f"\nzapisano {OUT / 'binary_params_effects.png'} i {OUT / 'binary_params_disagreements.png'}")
