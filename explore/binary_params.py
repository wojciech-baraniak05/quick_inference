# %%
"""Które konfiguracje w data/results/binary_params.parquet coś zmieniają i co dzieje się
w niezgodnościach z pełnym lasem. Uruchomienie z katalogu repozytorium:
python explore/binary_params.py; inny katalog z wynikami podaje zmienna RESULTS_DIR.
Zapisuje explore/binary_params_effects.png i explore/binary_params_disagreements.png."""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(os.environ.get("RESULTS_DIR", "data/results"))
OUT = Path(__file__).resolve().parent if "__file__" in globals() else Path("explore")
# pełny las przebiegu: ten sam podział danych i ten sam zbiór treningowy (*_val uczą się na
# train_no_val, więc porównanie z lasem z train dawałoby ~0.7% sztucznych niezgodności)
KEY = ["dataset", "seed", "forest_data"]
EDGES = [0.1, 0.2, 0.4, 0.6, 0.8]  # wewnętrzne granice przedziałów marginesu głosowania
BIN_LABELS = ["0-.1", ".1-.2", ".2-.4", ".4-.6", ".6-.8", ".8-1"]
FOCUS = ["HYPER_pi98", "HYPER_pi98_val", "MARGINPI_pi98_norank", "MARGINPI_pi98_val",
         "OWN_lam0.5_pi98", "IB_pi98", "GLEE_pi98", "GLEE_pi98_mv5", "GLEE_pi98_soft",
         "MARGIN_k0", "MARGINWC_k2_norm", "MARGINPI_pi98", "HYPER_pi98_bal"]
TREE_LINES = ["GLEE_pi98", "IB_pi98", "OWN_lam0.5_pi98", "HYPER_pi98",
              "MARGINPI_pi98_norank", "MARGIN_k0"]
PANELS = {"glee": ["glee"], "hyper": ["hyper"], "own": ["own"],
          "rodzina margin": ["margin", "margin_pi", "margin_wc"]}
RED, BLUE, GRAY = "#e34948", "#2a78d6", "#b4b2a9"
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 200)


def rate(values):
    return values.mean() if values.size else np.nan


# %% tylko batch: tryb online przewiduje 500 próbek, za mało, żeby porównywać jakość
cols = ["dataset", "seed", "method", "method_type", "params", "forest_data", "T",
        "y_true", "y_pred", "y_proba", "proba_classes", "n_used"]
df = pd.read_parquet(RESULTS / "binary_params.parquet", columns=cols,
                     filters=[("mode", "==", "batch")]).reset_index(drop=True)
full = df[df.method_type == "full_voting"].drop_duplicates(KEY).set_index(KEY)
print(f"{len(df)} przebiegów batch, {df.method.nunique()} konfiguracji, "
      f"zbiory: {sorted(df.dataset.unique())}")


# %% każdy przebieg -> kilka liczb względem pełnego lasu z tych samych danych
def reduce_run(r):
    f = full.loc[tuple(r[k] for k in KEY)]
    y, pred, used = np.asarray(r.y_true), np.asarray(r.y_pred), np.asarray(r.n_used) / r["T"]
    pred_full = np.asarray(f.y_pred)
    proba_full = np.asarray(f.y_proba).reshape(len(y), -1)
    margin = np.abs(2 * proba_full[:, list(f.proba_classes).index(1)] - 1)  # 0 = remis, 1 = jednogłośnie
    dis = pred != pred_full
    lost, gained = (pred_full == 1) & (pred == 0), (pred_full == 0) & (pred == 1)
    run = dict(
        disagree=dis.mean(), trees=used.mean(),
        acc=(pred == y).mean(), acc_full=(pred_full == y).mean(),
        dis_full1=rate(dis[pred_full == 1]), dis_full0=rate(dis[pred_full == 0]),
        n_dis=dis.sum(), config_right=(pred[dis] == y[dis]).sum(),
        pos=(y == 1).sum(), tp=((pred == 1) & (y == 1)).sum(), fp=((pred == 1) & (y == 0)).sum(),
        lost_tp=(lost & (y == 1)).sum(), lost_fp=(lost & (y == 0)).sum(),
        gained_tp=(gained & (y == 1)).sum(), gained_fp=(gained & (y == 0)).sum())
    b = np.digitize(margin, EDGES)
    by_bin = pd.DataFrame({"method": r.method, "dataset": r.dataset, "bin": BIN_LABELS,
                           "n": np.bincount(b, minlength=6),
                           "n_dis": np.bincount(b, weights=dis, minlength=6),
                           "trees_sum": np.bincount(b, weights=used, minlength=6)})
    return run, by_bin


reduced = [reduce_run(r) for _, r in df.iterrows()]
runs = pd.concat([df[["dataset", "seed", "method", "method_type", "forest_data", "params"]],
                  pd.DataFrame([run for run, _ in reduced])], axis=1)
bins = pd.concat([b for _, b in reduced], ignore_index=True)
del df, reduced  # listy per próbka nie są już potrzebne

base = runs[runs.method_type == "full_voting"]
assert (base.disagree == 0).all() and np.allclose(base.trees, 1), "pełny las musi zgadzać się sam ze sobą"
FULL_IMB = base[(base.dataset == "imbalanced") & (base.forest_data == "train")][["tp", "fp", "pos"]].sum()

# %% parametry z JSON; domyślna konfiguracja typu ma najczęstszą wartość każdego parametru
params = pd.json_normalize(runs.params.map(json.loads)).drop(columns="seed", errors="ignore")
params = params.map(lambda v: "none" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
PARAMS = list(params.columns)  # seed parametru tylko podąża za order, więc jest pominięty
runs = pd.concat([runs, params], axis=1)
runs = runs[runs.method_type != "full_voting"].reset_index(drop=True)
runs["acc_gap"] = runs.acc - runs.acc_full


def default_config(g):
    """Konfiguracja z najczęstszą wartością każdego zmienianego parametru (np. GLEE_pi98,
    OWN_lam0.5_pi98); gdy takiej nie ma (margin_wc), ta o najkrótszej nazwie."""
    vary = [p for p in PARAMS if g[p].nunique() > 1]
    match = g[(g[vary] == g[vary].mode().iloc[0]).all(axis=1)]
    return (match if len(match) else g).sort_values("method", key=lambda s: s.str.len()).iloc[0]


defaults = {mt: default_config(g) for mt, g in runs.groupby("method_type")}
print("\nkonfiguracje domyślne:", {mt: d.method for mt, d in defaults.items()})

# %% efekt parametru w parach: jedna wartość zmieniona, reszta (oraz zbiór i seed) bez zmian
METRICS = ["trees", "disagree", "acc_gap"]
rows = []
for mt, g in runs.groupby("method_type"):
    vary = [p for p in PARAMS if g[p].nunique() > 1]
    for p in vary:
        ref = defaults[mt][p]
        wide = g.pivot_table(index=["dataset", "seed", *[c for c in vary if c != p]],
                             columns=p, values=METRICS)
        for v in g[p].unique():
            if v == ref:
                continue
            diff = (wide.xs(v, axis=1, level=1) - wide.xs(ref, axis=1, level=1)).dropna()
            if diff.empty:  # brak par różniących się tylko tym parametrem (np. margin_wc)
                continue
            row = dict(method_type=mt, param=p, change=f"{ref} -> {v}", pairs=len(diff))
            for m in METRICS:
                row[f"d_{m}_pp"] = 100 * diff[m].mean()
            for m in ["trees", "disagree"]:  # odsetek par, w których zmiana idzie w tę samą stronę
                row[f"same_sign_{m}"] = max((diff[m] > 0).mean(), (diff[m] < 0).mean())
            rows.append(row)
effects = pd.DataFrame(rows)

# kolejność drzew (order) to poziom szumu: zmiana "coś daje", gdy jest > 2x największy efekt
# order i idzie w tę samą stronę w >= 75% par
noise = effects[effects.param == "order"][["d_trees_pp", "d_disagree_pp"]].abs().max()
effects["differs"] = ((effects.d_trees_pp.abs() > 2 * noise.d_trees_pp) & (effects.same_sign_trees >= 0.75)) | \
                     ((effects.d_disagree_pp.abs() > 2 * noise.d_disagree_pp) & (effects.same_sign_disagree >= 0.75))
effects["size"] = effects[["d_trees_pp", "d_disagree_pp"]].abs().max(axis=1)
print(f"\npoziom szumu (order): drzewa {noise.d_trees_pp:.2f} pp, niezgodność {noise.d_disagree_pp:.2f} pp")
print("\nEfekt zmiany jednego parametru (pp = punkty procentowe, średnia po parach):")
print(effects.sort_values(["method_type", "size"], ascending=[True, False])
      .drop(columns="size").round(2).to_string(index=False))

# %% wykres 1: gdzie obraz się zmienia (udział drzew vs niezgodność, jeden punkt = konfiguracja)
cfg = runs.groupby(["method_type", "method"], as_index=False).agg(
    trees=("trees", "mean"), disagree=("disagree", "mean"), **{p: (p, "first") for p in PARAMS})


def change_label(row):
    d = defaults[row.method_type]
    diff = ", ".join(f"{p}={row[p]}" for p in PARAMS if p != "order" and row[p] != d[p])
    if row.method_type.startswith("margin"):
        return f"{row.method_type}: {diff or 'domyślna'}"
    return diff or "domyślna"


cfg["label"] = cfg.apply(change_label, axis=1)
MARKERS = {"fixed": "o", "random": "^", "shuffled": "s", "none": "o"}
fig, axes = plt.subplots(2, 2, figsize=(14, 10.5))
for ax, (title, types) in zip(axes.flat, PANELS.items()):
    sub = cfg[cfg.method_type.isin(types)]
    colors, i = {}, 0
    for lab in sub.label.unique():
        if lab.endswith("domyślna"):
            colors[lab] = "0.35"
        else:
            colors[lab], i = f"C{i % 10}", i + 1
    for lab, g in sub.groupby("label", sort=False):
        for j, (order, h) in enumerate(g.groupby("order")):
            ax.scatter(100 * h.trees, 100 * h.disagree, color=colors[lab], marker=MARKERS[order],
                       s=80 if lab.endswith("domyślna") else 50, edgecolor="white", linewidth=0.6,
                       label=lab if j == 0 else None, zorder=3)
    if title == "rodzina margin":
        for _, r in sub.iterrows():
            ax.annotate(r.method, (100 * r.trees, 100 * r.disagree), fontsize=7,
                        xytext=(4, 3), textcoords="offset points")
    ax.set(title=title, xlabel="użyte drzewa (% z 501)", ylabel="niezgodność z pełnym lasem (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")
fig.suptitle("binary_params, batch, średnia z 3 zbiorów x 3 seedy; kształt = order: "
             "o fixed, ^ random, kwadrat shuffled. Punkty na szarej konfiguracji domyślnej = brak efektu.",
             fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "binary_params_effects.png", dpi=130)

# %% wewnątrz niezgodności: tabela na zbiór dla wybranych konfiguracji
focus = runs[runs.method.isin(FOCUS)]
table = focus.groupby(["dataset", "method"]).agg(
    disagree=("disagree", "mean"), dis_when_full_says_1=("dis_full1", "mean"),
    dis_when_full_says_0=("dis_full0", "mean"), n_dis=("n_dis", "sum"),
    config_right=("config_right", "sum"), tp=("tp", "sum"), pos=("pos", "sum"))
table["config_right_share"] = table.config_right / table.n_dis  # kto ma rację przy niezgodności
table["recall_1"] = table.tp / table.pos
print("\nNiezgodności z pełnym lasem (udziały; config_right_share = konfiguracja trafia y_true):")
print((table.drop(columns=["config_right", "tp", "pos"]) * [100, 100, 100, 1, 100, 100])
      .round(2).to_string())

# %% wykres 2: gdzie są niezgodności, klasa mniejszościowa i prawdziwe etykiety
imb = focus[focus.dataset == "imbalanced"].groupby("method")[
    ["tp", "fp", "pos", "lost_tp", "lost_fp", "gained_tp", "gained_fp"]].sum().loc[FOCUS]
imb["recall"] = 100 * imb.tp / imb.pos
imb["precision"] = 100 * imb.tp / (imb.tp + imb.fp)
full_recall = 100 * FULL_IMB.tp / FULL_IMB.pos
ypos = np.arange(len(FOCUS))

fig = plt.figure(figsize=(16, 16))
grid = fig.add_gridspec(3, 6)

# 1) udział próbek vs udział niezgodności w przedziałach marginesu pełnego lasu
pooled = bins[bins.method.isin(FOCUS)].groupby(["dataset", "bin"], sort=False)[["n", "n_dis"]].sum()
for k, ds in enumerate(sorted(bins.dataset.unique())):
    ax = fig.add_subplot(grid[0, 2 * k:2 * k + 2])
    p = pooled.loc[ds].reindex(BIN_LABELS)
    x = np.arange(len(BIN_LABELS))
    ax.bar(x - 0.2, 100 * p.n / p.n.sum(), 0.4, color=GRAY, label="udział próbek")
    ax.bar(x + 0.2, 100 * p.n_dis / p.n_dis.sum(), 0.4, color=BLUE, label="udział niezgodności")
    ax.set(title=ds, xticks=x, xticklabels=BIN_LABELS, ylim=(0, 100),
           xlabel="margines pełnego lasu |2p1-1|", ylabel="%" if k == 0 else None)
    ax.grid(axis="y", alpha=0.3)
    if k == 0:
        ax.legend(fontsize=8)


def barh_sides(ax, left, right, left_colors, right_colors, labels, title, xlabel):
    """Słupki rozbieżne: left (lista serii) w lewo, right w prawo, serie ułożone jedna na drugiej."""
    acc = np.zeros(len(labels))
    for vals, c in zip(left, left_colors):
        ax.barh(ypos, -vals, left=-acc, color=c, height=0.6)
        acc = acc + vals
    acc = np.zeros(len(labels))
    for vals, c in zip(right, right_colors):
        ax.barh(ypos, vals, left=acc, color=c, height=0.6)
        acc = acc + vals
    ax.set_yticks(ypos, labels, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="0.3", linewidth=0.8)
    ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):g}")
    ax.set(title=title, xlabel=xlabel)
    ax.grid(axis="x", alpha=0.3)
    return acc


# 2) utracone vs zyskane przewidywania klasy 1 względem pełnego lasu
ax = fig.add_subplot(grid[1, 0:3])
end = barh_sides(ax, [(imb.lost_tp + imb.lost_fp).values], [(imb.gained_tp + imb.gained_fp).values],
                 [RED], [BLUE], FOCUS,
                 f"imbalanced: klasa 1 utracona (czerwone) / zyskana (niebieskie) wobec pełnego lasu\n"
                 f"etykieta = recall klasy 1 (pełny las {full_recall:.1f}%)", "liczba próbek (3 seedy)")
for i, r in enumerate(imb.itertuples()):
    ax.annotate(f"{r.recall:.1f}%", (end[i], i), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8)

# 4) względem prawdziwych etykiet: TP vs FP
ax = fig.add_subplot(grid[1, 3:6])
tp = np.r_[FULL_IMB.tp, imb.tp.values]
fp = np.r_[FULL_IMB.fp, imb.fp.values]
names = ["pełny las (odniesienie)", *FOCUS]
ypos = np.arange(len(names))
end = barh_sides(ax, [fp], [tp], [RED], [BLUE], names,
                 "imbalanced wobec y_true: FP (czerwone) / TP (niebieskie)\n"
                 f"etykieta = recall / precision, {FULL_IMB.pos} prawdziwych 1", "liczba próbek (3 seedy)")
ax.axvline(FULL_IMB.tp, color="0.3", linestyle="--", linewidth=0.8)
for i in range(len(names)):
    ax.annotate(f"{100 * tp[i] / FULL_IMB.pos:.1f}% / {100 * tp[i] / max(tp[i] + fp[i], 1):.0f}%",
                (end[i], i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8)

# 5) zmiany wobec pełnego lasu rozbite według prawdziwej klasy
ax = fig.add_subplot(grid[2, 0:3])
ypos = np.arange(len(FOCUS))
barh_sides(ax, [imb.lost_tp.values, imb.lost_fp.values], [imb.gained_tp.values, imb.gained_fp.values],
           [RED, BLUE], [BLUE, RED], FOCUS,
           "imbalanced: zmiany wobec pełnego lasu według y_true\n"
           "lewo = utracone, prawo = zyskane; niebieskie = w stronę prawdy, czerwone = od prawdy",
           "liczba próbek (3 seedy)")

# 3) ile drzew idzie na trudne (remisowe) próbki
ax = fig.add_subplot(grid[2, 3:6])
tl = bins[(bins.dataset == "imbalanced") & bins.method.isin(TREE_LINES)]
tl = tl.groupby(["method", "bin"], sort=False)[["trees_sum", "n"]].sum()
for m in TREE_LINES:
    s = tl.loc[m].reindex(BIN_LABELS)
    ax.plot(BIN_LABELS, 100 * s.trees_sum / s.n, marker="o", label=m)
ax.set(yscale="log", title="imbalanced: użyte drzewa według marginesu pełnego lasu",
       xlabel="margines pełnego lasu |2p1-1| (0 = remis)", ylabel="użyte drzewa (%)")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig(OUT / "binary_params_disagreements.png", dpi=130)
print(f"\nzapisano {OUT / 'binary_params_effects.png'} i {OUT / 'binary_params_disagreements.png'}")
