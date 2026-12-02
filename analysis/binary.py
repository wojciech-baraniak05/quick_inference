# %%
"""Analiza wyników benchmarku dla klasyfikacji binarnej: jakość, koszt, zgodność z pełnym
lasem (hard voting), szybkość i testy statystyczne równoważności metod z full_voting.

Czyta plik wyników (tylko dane surowe: y_true, y_pred, n_used, time_s), domyślnie
binary_main.parquet (2x5 CV), a dopóki go nie ma - binary_full.parquet (podział train/test,
fold = 0). Domyślnie pracuje na małym pliku testowym (binary_test.parquet, tworzony z pełnego
pliku w komórce 1); pełna analiza po ustawieniu RESULTS_FILE = FULL_FILE. Testy statystyczne
pochodzą z stat_tests.py (te same co w report.py).

Uruchomienie: komórkami (# %%) w VS Code albo całość z katalogu głównego:
    python analysis/binary.py
"""
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    from IPython.display import display
except ImportError:                                 # bez IPython: zwykły wydruk
    def display(obj: object) -> None:
        print(obj.to_string() if isinstance(obj, pd.DataFrame) else obj)


def _find_root() -> Path:
    """Katalog główny repozytorium (ten z analysis/metrics.py): od pliku, a w Interactive
    Window, gdzie __file__ bywa nieustawione, od katalogu roboczego w górę."""
    starts = [Path(__file__).resolve().parent] if "__file__" in globals() else []
    starts.append(Path.cwd().resolve())
    for start in starts:
        for p in (start, *start.parents):
            if (p / "analysis" / "metrics.py").exists() and (p / "src").is_dir():
                return p
    raise FileNotFoundError("repository root (directory with analysis/ and src/) not found")


ROOT = _find_root()
# analysis/ (metrics, tradeoff) i src (benchmarking, methods) na początek ścieżki
for _p in (ROOT / "src", ROOT / "analysis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import stat_tests as st  # noqa: E402
from benchmarking import run_columns  # noqa: E402
from data_paths import RESULTS_DIR  # noqa: E402
from metrics import REF_FULL, REF_RF, compute_metrics  # noqa: E402

# binary_main.parquet (configs/binary_config_main.toml), a bez niego starszy binary_full
FULL_FILE = next((p for p in (RESULTS_DIR / "binary_main.parquet",
                              RESULTS_DIR / "binary_full.parquet") if p.exists()),
                 RESULTS_DIR / "binary_main.parquet")
TEST_FILE = RESULTS_DIR / "binary_test.parquet"
RESULTS_FILE = TEST_FILE            # FULL_FILE: pełna analiza (wszystkie seedy)
TEST_SEEDS = [1]                    # seedy w pliku testowym (przy CV: wszystkie foldy seeda)
REBUILD_TEST = False                # True: plik testowy od nowa (np. po nowym przebiegu)
FILTERS: dict[str, object] = {}     # zawężenie do jednego ustawienia, gdy plik ma kilka,
                                    # np. {"forest_data": "train"} (config z val_size > 0)

REF = REF_FULL                      # "full_voting": pełny las, hard voting
ALPHA = 0.05
EQ_MARGIN = 0.005                   # margines równoważności TOST: ±0.5 pp
QUALITY_MODE = "batch"              # jakość, zgodność i testy na pełnym X_test

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 300)
pd.set_option("display.float_format", "{:.4f}".format)
sns.set_theme(style="whitegrid", context="notebook")
BLUE, ORANGE = sns.color_palette("colorblind")[:2]


def show(fig: plt.Figure) -> None:
    """Pokazuje wykres i zamyka figurę (przy uruchomieniu całości nie zbierają się)."""
    fig.tight_layout()
    plt.show()
    plt.close(fig)


def title(text: str) -> None:
    print(f"\n=== {text} ===")


# %% [markdown]
# ## Pomocnicze: metryki z macierzy pomyłek, tabele, diagram CD
# Testy statystyczne (Holm, McNemar, TOST, Wilcoxon, Friedman, Nemenyi): stat_tests.py.

# %%
def confusion(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Macierz pomyłek 2x2 (wiersze: klasa prawdziwa, kolumny: przewidziana)."""
    t = np.searchsorted(labels, y_true)
    p = np.searchsorted(labels, y_pred)
    return np.bincount(t * len(labels) + p, minlength=len(labels) ** 2).reshape(
        len(labels), len(labels))


def _div(a: float, b: float) -> float:
    return a / b if b else 0.0


def quality(C: np.ndarray, minority: int) -> dict[str, float]:
    """Metryki jakości z macierzy pomyłek; minority = indeks klasy mniejszościowej.

    Balans klas: w binarnej klasyfikacji macro recall to balanced accuracy, więc widok
    „każda klasa waży tyle samo” dają bal_accuracy i f1_macro, a precision / recall / f1 są
    liczone dla klasy mniejszościowej (klasa „pozytywna”, ta, na której błędy kosztują
    najwięcej). MCC korzysta z całej macierzy i nie premiuje zgadywania klasy większościowej."""
    n = C.sum()
    tp = np.diag(C)
    recall = np.array([_div(tp[c], C[c].sum()) for c in range(len(C))])
    precision = np.array([_div(tp[c], C[:, c].sum()) for c in range(len(C))])
    f1 = np.array([_div(2 * p * r, p + r) for p, r in zip(precision, recall)])
    TP, FN = C[minority, minority], C[minority].sum() - C[minority, minority]
    FP = C[:, minority].sum() - TP
    TN = n - TP - FN - FP
    denom = np.sqrt(float(TP + FP) * (TP + FN) * (TN + FP) * (TN + FN))
    return {
        "accuracy": tp.sum() / n,
        "bal_accuracy": recall.mean(),
        "precision": precision[minority],
        "recall": recall[minority],
        "f1": f1[minority],
        "f1_macro": f1.mean(),
        "mcc": _div(float(TP) * TN - float(FP) * FN, denom),
    }


def med_std(df: pd.DataFrame, value: str, index: str | list[str], columns: str,
            scale: float = 1.0, digits: int = 4) -> pd.DataFrame:
    """Tabela „mediana ± std” (po przebiegach: seedy i foldy) wartości value."""
    g = df.groupby([*np.atleast_1d(index), columns], sort=False)[value]
    agg = pd.DataFrame({"med": g.median() * scale, "std": g.std() * scale})
    cell = agg.apply(lambda r: f"{r['med']:.{digits}f} ± {r['std']:.{digits}f}", axis=1)
    return cell.unstack(columns)


def cd_diagram(ranks: pd.Series, cd: float, label: str) -> None:
    """Diagram różnic krytycznych: średnie rangi (1 = najlepsza), kreski łączą metody,
    których rangi różnią się o mniej niż CD (nierozróżnialne testem Nemenyi)."""
    r = ranks.sort_values()
    k = len(r)
    half = (k + 1) // 2
    fig, ax = plt.subplots(figsize=(10, 1.4 + 0.42 * half))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-half - 0.6, 2.2)
    ax.axhline(0, color="0.3", lw=1)
    for x in range(1, k + 1):
        ax.plot([x, x], [0, 0.15], color="0.3", lw=1)
        ax.text(x, 0.35, str(x), ha="center", fontsize=9)
    ax.plot([1, 1 + cd], [1.4, 1.4], color="0.1", lw=2)
    ax.text(1 + cd / 2, 1.65, f"CD = {cd:.2f}", ha="center", fontsize=9)
    for i, (name, rank) in enumerate(r.items()):
        y = -(i % half) - 1.2
        left = i < half
        x_text = 0.55 if left else k + 0.45
        ax.plot([rank, rank, x_text], [0, y, y], color="0.45", lw=0.8)
        ax.text(x_text, y + 0.12, f"{name} ({rank:.2f})", fontsize=8.5,
                ha="left" if left else "right", va="bottom")
    # grupy: maksymalne ciągi metod (wg rangi) o rozpiętości < CD
    vals = r.to_numpy()
    groups, last_end = [], -1
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and j > last_end:
            groups.append((i, j))
            last_end = j
    for g, (i, j) in enumerate(groups):
        y = -0.35 - 0.18 * g
        ax.plot([vals[i] - 0.03, vals[j] + 0.03], [y, y], color="0.1", lw=3)
    ax.set_title(f"{label}: mean ranks (Nemenyi, alpha={ALPHA})", fontsize=10)
    ax.axis("off")
    show(fig)


# %% [markdown]
# ## 1. Plik testowy do szybkich analiz

# %%
def make_test_file(src: Path, dst: Path, seeds: list[int]) -> Path:
    """Plik testowy w tym samym formacie co src: tylko zbiory binarne (l == 2) i podane
    seedy, wiersze i tablice bez zmian. Zapis przez plik tymczasowy i podmianę."""
    raw = pd.read_parquet(src, filters=[("l", "==", 2), ("seed", "in", list(seeds))])
    if raw.empty:
        raise ValueError(f"make_test_file: no binary runs with seeds {seeds} in {src}")
    missing = sorted(set(seeds) - set(raw["seed"]))
    if missing:
        print(f"warning: seeds {missing} not in {src.name}")
    tmp = dst.with_name(dst.name + ".tmp")
    raw.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(dst)
    return dst


if RESULTS_FILE == TEST_FILE and (REBUILD_TEST or not TEST_FILE.exists()):
    make_test_file(FULL_FILE, TEST_FILE, TEST_SEEDS)
    print(f"test file written: {TEST_FILE} ({TEST_FILE.stat().st_size / 2**20:.1f} MB, "
          f"from {FULL_FILE.name}, seeds {TEST_SEEDS})")
print(f"results: {RESULTS_FILE}")

# %% [markdown]
# ## 2. Wczytanie, metryki z metrics.py, kompletność przebiegów

# %%
raw = pd.read_parquet(RESULTS_FILE)
raw = raw[raw["l"] == 2]
for _col, _val in FILTERS.items():
    raw = raw[raw[_col] == _val]
raw = raw.reset_index(drop=True)
if "fold" not in raw:                               # stare pliki: podział train/test
    raw["fold"] = 0
KEY = ["dataset", "seed", "fold"]                   # przebieg (fold = 0 przy train/test)
dup = raw.duplicated([*KEY, "mode", "method"])
if dup.any():
    varying = [c for c in run_columns(raw) if c not in (*KEY, "n_train", "n_test", "n_online")
               and raw.groupby("dataset")[c].nunique(dropna=False).max() > 1]
    raise ValueError(f"the same (dataset, seed, fold, mode, method) more than once: the file "
                     f"mixes runs with different settings ({', '.join(varying)}); choose one "
                     f"in FILTERS")

# przebieg (zbiór, seed, fold, tryb) musi mieć wszystkie metody, inaczej porównania sparowane
# (każda metoda na tych samych próbkach) nie mają sensu
METHODS = list(dict.fromkeys(raw["method"]))        # kolejność z pliku
full_set = set(METHODS)
complete = raw.groupby([*KEY, "mode"])["method"].transform(lambda s: set(s) == full_set)
if not complete.all():
    dropped = raw.loc[~complete, [*KEY, "mode"]].drop_duplicates()
    print(f"dropped {len(dropped)} incomplete (dataset, seed, fold, mode) groups:")
    print(dropped.to_string(index=False))
    raw = raw[complete].reset_index(drop=True)
if REF not in METHODS:
    raise ValueError(f"{REF} not in the results: no reference for agreement and tests")

m = compute_metrics(raw)                            # metrics.py: ten sam indeks co raw
T = int(raw["T"].iloc[0])
MODES = list(dict.fromkeys(raw["mode"]))
EARLY = [x for x in METHODS if x not in (REF, REF_RF)]   # metody wczesnego zatrzymania
HAS_RF = REF_RF in METHODS

FOLDS = int(raw["fold"].nunique()) if raw["fold"].max() > 0 else 0
print(f"{len(raw)} rows | datasets: {raw['dataset'].nunique()} | seeds: "
      f"{sorted(raw['seed'].unique().tolist())} | "
      f"{f'{FOLDS}-fold CV' if FOLDS else 'train/test split'} | modes: {MODES} | T = {T}")
print(f"methods ({len(METHODS)}): {', '.join(METHODS)}")

# %% [markdown]
# ## 3. Sanity checks

# %%
# y_true to samo dla wszystkich metod w przebiegu
same_y = raw.groupby([*KEY, "mode"])["y_true"].apply(
    lambda s: all(np.array_equal(s.iloc[0], y) for y in s))
print(f"y_true identical within every run: {bool(same_y.all())}")

# tryb online liczy pierwsze n_online próbek X_test: dla metod deterministycznych predykcje
# muszą być prefiksem predykcji batch (losowa kolejność drzew może je zmieniać)
if {"batch", "online"} <= set(MODES):
    b = raw[raw["mode"] == "batch"].set_index([*KEY, "method"])["y_pred"]
    o = raw[raw["mode"] == "online"].set_index([*KEY, "method"])["y_pred"]
    prefix = pd.Series([np.array_equal(o[i], b[i][:len(o[i])]) for i in o.index], index=o.index)
    title("share of runs with online predictions == batch prefix")
    display(prefix.groupby(level="method", sort=False).mean().rename("share").to_frame().T)

# pary metod z identycznymi predykcjami we wszystkich przebiegach (np. *_top2 dla 2 klas):
# w testach rangowych liczy się tylko pierwsza z pary (remis z samą sobą zaniża rangi)
bq = raw[raw["mode"] == QUALITY_MODE].set_index([*KEY, "method"])["y_pred"]
runs_q = bq.index.droplevel("method").unique()
pairs = []
for a, c in combinations(METHODS, 2):
    share = np.mean([np.array_equal(bq[(*r, a)], bq[(*r, c)]) for r in runs_q])
    if share >= 0.5:
        pairs.append({"method": a, "same_as": c, "identical_runs": share})
pairs = pd.DataFrame(pairs, columns=["method", "same_as", "identical_runs"])
DUPLICATES = sorted(set(pairs.loc[pairs["identical_runs"] == 1, "same_as"]))
title(f"method pairs with identical predictions in >= 50% of runs ({QUALITY_MODE})")
display(pairs)
print(f"excluded from rank tests (duplicates): {DUPLICATES or 'none'}")

# %% [markdown]
# ## 4. Balans klas i metryki z próbek

# %%
# klasa mniejszościowa zbioru: najrzadsza w y_true po wszystkich przebiegach
first = raw[(raw["mode"] == QUALITY_MODE) & (raw["method"] == REF)]
balance = []
for ds, g in first.groupby("dataset", sort=False):
    y = np.concatenate(g["y_true"].to_list())
    labels, counts = np.unique(y, return_counts=True)
    balance.append({"dataset": ds, "labels": labels, "minority": labels[counts.argmin()],
                    "n_test": int(g["n_test"].iloc[0]),
                    "minority_share": counts.min() / counts.sum(),
                    "imbalance_ratio": counts.max() / counts.min()})
balance = pd.DataFrame(balance).set_index("dataset").sort_values("imbalance_ratio")
DATASETS = balance.index.tolist()                   # kolejność: od zbalansowanych
title("class balance of the test sets (pooled over runs)")
display(balance.drop(columns="labels"))


def sample_metrics(raw: pd.DataFrame) -> pd.DataFrame:
    """Metryki liczone z tablic, wiersz na (zbiór, seed, fold, tryb, metoda): jakość,
    zgodność z full_voting (też w podziale na klasy), anatomia niezgodności i koszt per klasa."""
    rows = []
    for key, g in raw.groupby([*KEY, "mode"], sort=False):
        ds = key[0]
        labels = balance.at[ds, "labels"]
        k_min = int(np.searchsorted(labels, balance.at[ds, "minority"]))
        y_true = g["y_true"].iloc[0]
        preds = dict(zip(g["method"], g["y_pred"]))
        used = dict(zip(g["method"], g["n_used"]))
        y_ref = preds[REF]
        ref_ok = y_ref == y_true
        is_min = y_true == labels[k_min]
        for name in g["method"]:
            y = preds[name]
            agree = y == y_ref
            ok = y == y_true
            row = {**dict(zip([*KEY, "mode"], key)), "method": name,
                   **quality(confusion(y_true, y, labels), k_min)}
            # zgodność zbalansowana: średnia ze zgodności w każdej klasie prawdziwej
            # (i osobno w klasach przewidzianych przez pełny las), plus na klasie rzadkiej
            by_true = [agree[y_true == c].mean() for c in labels if (y_true == c).any()]
            by_ref = [agree[y_ref == c].mean() for c in labels if (y_ref == c).any()]
            row.update(
                n=len(y), n_agree=int(agree.sum()),
                agree_full=agree.mean(), agree_full_bal=np.mean(by_true),
                agree_full_bal_ref=np.mean(by_ref),
                agree_full_min=agree[is_min].mean() if is_min.any() else np.nan,
                # niezgodności: rację ma metoda (b) albo pełny las (c); McNemar na (b, c)
                n_dis=int((~agree).sum()), b=int((ok & ~ref_ok).sum()),
                c=int((~ok & ref_ok).sum()),
                dis_min=int((~agree & is_min).sum()),
                trees_minority=used[name][is_min].mean() if is_min.any() else np.nan,
                trees_majority=used[name][~is_min].mean(),
            )
            rows.append(row)
    return pd.DataFrame(rows)


s = sample_metrics(raw)
# do metryk z próbek dochodzą czas, przyspieszenie i liczby drzew z compute_metrics
cols = ["time_s", "ms_per_sample", "speedup_vs_full", "speedup_vs_rf", "trees_mean",
        "trees_median", "trees_max", "trees_min", "trees_frac", "agree_rf", "pi", "test_size"]
cols = [c for c in cols if c in m.columns]
df = s.merge(m[[*KEY, "mode", "method", *cols]], on=[*KEY, "mode", "method"])
df["us_per_tree"] = df["time_s"] / (df["trees_mean"] * df["n"]) * 1e6
df["saved_trees"] = 1 - df["trees_frac"]
assert np.allclose(df["agree_full"], df.merge(m, on=[*KEY, "mode", "method"])["agree_full_y"])
q = df[df["mode"] == QUALITY_MODE]

# różnice względem full_voting w tym samym przebiegu (sparowane)
ref_q = q[q["method"] == REF].set_index(KEY)
QUAL = ["accuracy", "bal_accuracy", "precision", "recall", "f1", "f1_macro", "mcc"]
for c in QUAL:
    q = q.assign(**{f"d_{c}": q[c].to_numpy() - ref_q.loc[
        pd.MultiIndex.from_frame(q[KEY]), c].to_numpy()})

# %% [markdown]
# ## 5. Metryki jakości (mediana ± std po przebiegach)

# %%
title(f"quality per method, median ± std over all runs ({QUALITY_MODE})")
display(pd.concat({c: med_std(q.assign(_="all"), c, "method", "_")["all"] for c in QUAL},
                  axis=1).loc[METHODS])

for c in ["accuracy", "bal_accuracy", "f1", "mcc"]:
    title(f"{c}: median ± std over runs (rows: datasets by imbalance ratio)")
    display(med_std(q, c, "dataset", "method").loc[DATASETS, METHODS])

# %%
# Δ względem full_voting w pp: diverging, zero = biały
fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)
for ax, c in zip(axes, ["accuracy", "bal_accuracy"]):
    piv = (q.groupby(["dataset", "method"])[f"d_{c}"].median().unstack()
           .loc[DATASETS, [x for x in METHODS if x != REF]] * 100)
    lim = max(np.abs(piv.to_numpy()).max(), 0.1)
    sns.heatmap(piv, ax=ax, cmap="RdBu", center=0, vmin=-lim, vmax=lim, annot=True,
                fmt=".2f", annot_kws={"size": 7}, cbar_kws={"label": "pp"})
    ax.set_title(f"Δ {c} vs {REF} [pp], median over runs")
    ax.set_xlabel("")
    ax.set_ylabel("")
show(fig)

fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
others = [x for x in METHODS if x != REF]
for ax, c in zip(axes, ["accuracy", "bal_accuracy"]):
    sns.boxplot(data=q[q["method"] != REF].assign(v=lambda d: d[f"d_{c}"] * 100), x="v",
                y="method", order=others, ax=ax, color=BLUE, fliersize=2, linewidth=1)
    ax.axvline(0, color="0.2", lw=1)
    for e in (-EQ_MARGIN, EQ_MARGIN):
        ax.axvline(e * 100, color="0.5", lw=1, ls="--")
    ax.set_title(f"Δ {c} vs {REF} per run [pp] (dashed: ±{EQ_MARGIN * 100:g} pp)")
    ax.set_xlabel("pp")
    ax.set_ylabel("")
show(fig)

# %% [markdown]
# ## 6. Metryki kosztu (mediana ± std)
# Koszt obliczeniowy względem pełnego lasu: liczba ewaluowanych drzew na próbkę,
# udział drzew (trees_frac), oszczędzone ewaluacje, czas na próbkę i na użyte drzewo
# (narzut metody), koszt osobno dla klasy rzadkiej i częstej.

# %%
COST = ["trees_mean", "trees_median", "trees_min", "trees_max", "trees_frac", "saved_trees",
        "trees_minority", "trees_majority", "ms_per_sample", "us_per_tree"]
for mode in MODES:
    title(f"cost per method, median ± std over runs ({mode})")
    dm = df[df["mode"] == mode].assign(_="all")
    display(pd.concat({c: med_std(dm, c, "method", "_", digits=3)["all"] for c in COST},
                      axis=1).loc[METHODS])

title(f"trees_frac: median ± std over runs ({QUALITY_MODE})")
display(med_std(q, "trees_frac", "dataset", "method").loc[DATASETS, METHODS])

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
piv = q.groupby(["dataset", "method"])["trees_frac"].median().unstack().loc[DATASETS, EARLY]
sns.heatmap(piv, ax=axes[0], cmap="Blues", vmin=0, annot=True, fmt=".2f",
            annot_kws={"size": 7}, cbar_kws={"label": "share of T"})
axes[0].set_title(f"trees_frac (share of {T} trees), median over runs")
axes[0].set_xlabel("")
axes[0].set_ylabel("")
# koszt na klasie rzadkiej / częstej: > 1 = rzadka klasa potrzebuje więcej drzew
ratio = (q.assign(r=q["trees_minority"] / q["trees_majority"])
         .groupby(["dataset", "method"])["r"].median().unstack().loc[DATASETS, EARLY])
# kolor w skali log2 (2× więcej i 2× mniej drzew tak samo intensywne), w komórkach iloraz
lim = max(np.abs(np.log2(ratio.to_numpy())).max(), 0.5)
sns.heatmap(np.log2(ratio), ax=axes[1], cmap="RdBu_r", center=0, vmin=-lim, vmax=lim,
            annot=ratio, fmt=".2f", annot_kws={"size": 7},
            cbar_kws={"label": "log2(minority / majority)"})
axes[1].set_title("trees used: minority / majority class, median over runs")
axes[1].set_xlabel("")
axes[1].set_ylabel("")
show(fig)

# rozkład n_used (ECDF, próbka z wszystkich przebiegów); pełny las i rf_sklearn = T zawsze
rng = np.random.default_rng(0)
nu = raw[(raw["mode"] == QUALITY_MODE) & raw["method"].isin(EARLY)]
fig, axes = plt.subplots(1, len(EARLY), figsize=(2.2 * len(EARLY), 3), sharey=True)
for ax, name in zip(np.atleast_1d(axes), EARLY):
    v = np.concatenate(nu.loc[nu["method"] == name, "n_used"].to_list())
    v = rng.choice(v, min(len(v), 50_000), replace=False)
    ax.ecdf(v, color=BLUE)
    ax.set_xscale("log")
    ax.set_xlim(1, T)
    ax.set_title(name, fontsize=8)
    ax.tick_params(labelsize=7)
np.atleast_1d(axes)[0].set_ylabel("ECDF")
fig.suptitle(f"trees used per sample (log), pooled over runs ({QUALITY_MODE})", fontsize=10)
show(fig)

# %% [markdown]
# ## 7. Zgodność z pełnym modelem (full_voting, hard voting)
# agree_full: odsetek próbek z tą samą klasą co pełny las; agree_full_bal: średnia
# zgodności w klasach prawdziwych (każda klasa waży tyle samo); agree_full_bal_ref: to samo
# w klasach przewidzianych przez pełny las; agree_full_min: zgodność na klasie rzadkiej.

# %%
AGREE = ["agree_full", "agree_full_bal", "agree_full_bal_ref", "agree_full_min"]
AGREE += ["agree_rf"] if HAS_RF else []
title(f"agreement per method, median ± std over runs ({QUALITY_MODE})")
display(pd.concat({c: med_std(q.assign(_="all"), c, "method", "_")["all"] for c in AGREE},
                  axis=1).loc[METHODS])
title("minimum over runs")
display(q.groupby("method")[AGREE].min().loc[METHODS])

for c in ["agree_full", "agree_full_bal", "agree_full_min"]:
    title(f"{c}: median ± std over runs")
    display(med_std(q, c, "dataset", "method").loc[DATASETS, EARLY])

# %%
fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)
for ax, c in zip(axes, ["agree_full", "agree_full_min"]):
    piv = q.groupby(["dataset", "method"])[c].median().unstack().loc[DATASETS, EARLY]
    sns.heatmap(piv, ax=ax, cmap="Blues", vmin=min(0.9, np.nanmin(piv.to_numpy())), vmax=1,
                annot=True, fmt=".3f", annot_kws={"size": 7})
    ax.set_title(f"{c}, median over runs")
    ax.set_xlabel("")
    ax.set_ylabel("")
show(fig)

fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
for ax, c in zip(axes, ["agree_full", "agree_full_bal"]):
    sns.stripplot(data=q[q["method"].isin(EARLY)], x=c, y="method", order=EARLY, ax=ax,
                  color=BLUE, size=3, alpha=0.6, jitter=0.25)
    for p in q["pi"].dropna().unique():
        ax.axvline(p, color=ORANGE, lw=1.2, ls="--")
    ax.set_title(f"{c} per run (dashed: pi)")
    ax.set_ylabel("")
show(fig)

# %%
# zgodność parami wszystkich metod: średnia po przebiegach
pair_agree = pd.DataFrame(np.eye(len(METHODS)), index=METHODS, columns=METHODS)
for a, c in combinations(METHODS, 2):
    v = np.mean([(bq[(*r, a)] == bq[(*r, c)]).mean() for r in runs_q])
    pair_agree.loc[a, c] = pair_agree.loc[c, a] = v
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(pair_agree, ax=ax, cmap="Blues", vmin=pair_agree.to_numpy().min(), vmax=1,
            annot=True, fmt=".3f", annot_kws={"size": 6.5}, square=True)
ax.set_title(f"pairwise prediction agreement, mean over runs ({QUALITY_MODE})")
show(fig)

# %%
# anatomia niezgodności z pełnym lasem: kto miał rację na próbkach, gdzie metoda ≠ full
# (w binarnej jedna z nich zawsze ma rację). net_pp = wpływ na accuracy w pp
dis = q[q["method"] != REF].groupby("method")[["n", "n_dis", "b", "c", "dis_min"]].sum()
dis = dis.assign(
    dis_rate=dis["n_dis"] / dis["n"],
    method_right=dis["b"] / dis["n_dis"].where(dis["n_dis"] > 0),
    full_right=dis["c"] / dis["n_dis"].where(dis["n_dis"] > 0),
    on_minority=dis["dis_min"] / dis["n_dis"].where(dis["n_dis"] > 0),
    net_pp=(dis["b"] - dis["c"]) / dis["n"] * 100,
).loc[[x for x in METHODS if x != REF]]
title(f"disagreements with {REF}, pooled over runs ({QUALITY_MODE}): who was right")
display(dis)

# %% [markdown]
# ## 8. Szybkość (mediana ± std)
# time_s: mediana z n_repeats powtórzeń dla wszystkich próbek trybu; ms_per_sample
# i przyspieszenie są porównywalne między zbiorami o różnym n_test.

# %%
SPEED = ["ms_per_sample", "speedup_vs_full"] + (["speedup_vs_rf"] if HAS_RF else [])
for mode in MODES:
    dm = df[df["mode"] == mode].assign(_="all")
    title(f"speed per method, median ± std over runs ({mode})")
    display(pd.concat({c: med_std(dm, c, "method", "_", digits=3)["all"] for c in SPEED},
                      axis=1).loc[METHODS])
    for c in ["ms_per_sample", "speedup_vs_full"]:
        title(f"{c}: median ± std over runs ({mode})")
        display(med_std(dm, c, "dataset", "method", digits=3).loc[DATASETS, METHODS])

# %%
fig, ax = plt.subplots(figsize=(12, 6))
sp = df[df["method"] != REF]
sns.boxplot(data=sp, x="speedup_vs_full", y="method", hue="mode", order=others,
            hue_order=MODES, ax=ax, palette=[BLUE, ORANGE][:len(MODES)], fliersize=2,
            linewidth=1, log_scale=True)
ax.axvline(1, color="0.2", lw=1)
ax.set_title(f"speedup vs {REF} per run (log; > 1 = faster)")
ax.set_ylabel("")
show(fig)

# %%
# kompromis szybkość / zgodność: mediany per metoda (punkty) i per zbiór (tło);
# front Pareto = metody, których żadna inna nie przewyższa w obu naraz
for mode in MODES:
    dm = df[(df["mode"] == mode) & df["method"].isin(EARLY)]
    per_ds = dm.groupby(["dataset", "method"])[["speedup_vs_full", "agree_full"]].median()
    per_m = dm.groupby("method")[["speedup_vs_full", "agree_full"]].median().loc[EARLY]
    sv, av = per_m["speedup_vs_full"].to_numpy(), per_m["agree_full"].to_numpy()
    pareto = [not any((sv[j] >= sv[i]) and (av[j] >= av[i]) and (sv[j] > sv[i] or
                      av[j] > av[i]) for j in range(len(sv))) for i in range(len(sv))]
    colors = [ORANGE if p else BLUE for p in pareto]
    fig, (ax0, ax) = plt.subplots(1, 2, figsize=(16, 6), width_ratios=[1, 1.3])
    # lewy: przegląd, mediana per zbiór (szare) i per metoda
    ax0.scatter(per_ds["speedup_vs_full"], per_ds["agree_full"], s=10, color="0.75")
    ax0.scatter(sv, av, s=40, color=colors, edgecolor="white", linewidth=1.5, zorder=3)
    ax0.set_title(f"per dataset (grey) and per method ({mode})", fontsize=10)
    # prawy: same metody, numery zamiast nazw (punkty leżą gęsto), nazwy w legendzie obok;
    # numery bliskich punktów jeden nad drugim
    ax.scatter(sv, av, s=40, color=colors, edgecolor="white", linewidth=1.5, zorder=3)
    placed: list[tuple[float, float]] = []
    y_span = av.max() - av.min() or 1e-3
    for i in np.argsort(av):
        near = sum(abs(np.log10(sv[i]) - px) < 0.06 and abs(av[i] - py) < 0.04 * y_span
                   for px, py in placed)
        placed.append((np.log10(sv[i]), av[i]))
        ax.annotate(str(i + 1), (sv[i], av[i]), xytext=(5 + 9 * near, 2),
                    textcoords="offset points", fontsize=8)
    ax.text(1.02, 1, "\n".join(f"{i + 1:>2}  {n}" for i, n in enumerate(EARLY)),
            transform=ax.transAxes, va="top", fontsize=8, family="monospace")
    ax.set_title("per method (orange = Pareto front)", fontsize=10)
    for a in (ax0, ax):
        a.set_xscale("log")
        a.set_xlabel(f"speedup vs {REF} (median)")
        a.set_ylabel("agree_full (median)")
    show(fig)
    print(f"[{mode}] Pareto front: {', '.join(n for n, p in zip(EARLY, pareto) if p)}")

# %% [markdown]
# ## 9. Testy statystyczne: czy metody są równoważne pełnemu lasowi
# Zawsze w trybie QUALITY_MODE (wszystkie próbki testowe), funkcje ze stat_tests.py (te same
# co w report.py). Przejście = wszystkie foldy jednego seeda: przy walidacji krzyżowej każda
# próbka zbioru jest w nim dokładnie raz, więc testy na poziomie próbek (9.1, 9.2) są
# liczone per przejście; suma po seedach liczyłaby te same próbki kilka razy i zaniżała p.
# Przy podziale train/test przejście = przebieg. Testy między metodami (9.4, 9.5) mają
# jednostkę zbiór: ich moc zależy od liczby zbiorów, nie seedów (plik testowy: mała moc).

# %%
qs = q.assign(ds=q["dataset"])                      # stat_tests: zbiór w kolumnie ds
N_DS = len(DATASETS)

# %% [markdown]
# ### 9.1 Gwarancja zgodności: agree_full >= pi
# Dokładny test dwumianowy per przejście, H0: P(zgodność) >= pi, H1: < pi; Holm per metoda.
# „raw_below” = agree_full < pi w próbce, „violations” = istotne po korekcie, ci_lo / ci_hi:
# przedział Cloppera-Pearsona łącznie po zbiorach (najszerszy po powtórzeniach).

# %%
pi_passes, pi_tests = st.pi_guarantee_table(qs[qs["method"] != REF], ALPHA)
title("agree_full >= pi guarantee (one-sided binomial per pass, Holm per method)")
display(pi_tests)
if len(pi_passes) and pi_passes["violation"].any():
    title("passes with a significant violation")
    display(pi_passes[pi_passes["violation"]])

# %% [markdown]
# ### 9.2 McNemar per przejście (metoda vs full_voting)
# Dokładny test na parach niezgodnych (b: rację ma tylko metoda, c: tylko pełny las), b i c
# zsumowane po foldach przejścia; Holm w obrębie (metoda, seed) po zbiorach. reject_all:
# zbiory, na których H0 odrzucono w każdym powtórzeniu (full_better_all: zawsze na korzyść
# pełnego lasu).

# %%
mc = st.mcnemar_table(qs, REF, ALPHA)
gm = mc.groupby("method", sort=False)
mcn = pd.DataFrame({
    "passes": gm.size(),
    "significant": gm["reject_H0"].sum(),
    "sig_better": gm["direction"].agg(lambda s: int((s == "method better").sum())),
    "sig_worse": gm["direction"].agg(lambda s: int((s == "full better").sum())),
    "median_p_holm": gm["p_holm"].median(),
}).join(st.mcnemar_summary(mc)[["reject_all", "full_better_all"]]).loc[others]
title("McNemar: method vs full_voting per pass (Holm per method and seed, over datasets)")
display(mcn)

# %% [markdown]
# ### 9.3 TOST: równoważność accuracy i balanced accuracy z full_voting (±EQ_MARGIN)
# Per zbiór: pary = przebiegi (seed, fold), wariancja z poprawką Nadeau-Bengio
# s² (1/J + n_test/n_train), bo zbiory uczące przebiegów się nakładają. Ogólnie: pary = zbiory
# (średnia różnica w zbiorze), bez poprawki.

# %%
TOST_METRICS = ["accuracy", "bal_accuracy"]
parts = [st.tost_table(qs, REF, c, EQ_MARGIN, ALPHA) for c in TOST_METRICS]
per_ds = pd.concat([a for a, _ in parts], ignore_index=True).rename(columns={"ds": "dataset"})
overall = pd.concat([b for _, b in parts], ignore_index=True)
for c in TOST_METRICS:
    title(f"TOST per dataset, {c} (±{EQ_MARGIN * 100:g} pp, pairs = runs, Nadeau-Bengio)")
    display(per_ds[per_ds["metric"] == c].pivot(index="dataset", columns="method",
                                                 values="verdict").loc[DATASETS, others])
title(f"TOST over datasets (pairs = datasets, ±{EQ_MARGIN * 100:g} pp)")
display(overall.set_index(["metric", "method"]))

fig, axes = plt.subplots(1, len(TOST_METRICS), figsize=(14, 0.4 * len(others) + 1.5),
                         sharey=True)
for ax, c in zip(axes, TOST_METRICS):
    o = overall[overall["metric"] == c].set_index("method").loc[others]
    y = np.arange(len(o))[::-1]
    colors = [BLUE if v == "equivalent" else ORANGE for v in o["verdict"]]
    ax.axvspan(-EQ_MARGIN * 100, EQ_MARGIN * 100, color="0.92", zorder=0)
    ax.axvline(0, color="0.3", lw=1)
    ax.hlines(y, o["ci_lo"] * 100, o["ci_hi"] * 100, color=colors, lw=2)
    ax.scatter(o["mean"] * 100, y, color=colors, s=30, zorder=3,
               edgecolor="white", linewidth=1.5)
    ax.set_yticks(y, o.index)
    ax.set_xlabel("pp")
    ax.set_title(f"Δ {c} vs {REF}: mean, {1 - 2 * ALPHA:.0%} CI\n(grey band "
                 f"±{EQ_MARGIN * 100:g} pp; blue = equivalent)", fontsize=10)
show(fig)

# %% [markdown]
# ### 9.4 Friedman (F Imana-Davenporta) + post-hoc (Demšar 2006)
# Bloki = zbiory (mediana po przebiegach), metody bez duplikatów. Ranga 1 = najlepsza.
# Decyzja Friedmana z testu F; post-hoc względem full_voting (z na średnich rangach, Holm)
# i Nemenyi (diagram CD) odrzucają H0 tylko po odrzuceniu H0 przez Friedmana.

# %%
RANKED = [x for x in METHODS if x not in DUPLICATES]
RANK_TESTS = [("bal_accuracy", QUALITY_MODE, False), ("trees_frac", QUALITY_MODE, True)]
RANK_TESTS += [("ms_per_sample", mode, True) for mode in MODES]
mean_ranks, fr_rows, post_parts = {}, [], []
for c, mode, lower_better in RANK_TESTS:
    piv = (df[(df["mode"] == mode) & df["method"].isin(RANKED)]
           .groupby(["dataset", "method"])[c].median().unstack()[RANKED])
    res, ranks, nem, post = st.friedman_nemenyi(piv, ALPHA, higher_better=not lower_better,
                                                control=REF)
    label = f"{c} ({mode})"
    mean_ranks[label] = ranks
    fr_rows.append({"metric": label, **res})
    if post is not None:
        post_parts.append(post.assign(metric=label))
    print(f"\nFriedman {label}: chi2 = {res['statistic']:.2f}, p = {res['p']:.2e}, "
          f"F = {res['F']:.2f}, p_F = {res['p_F']:.2e}, N = {res['N']} datasets, "
          f"k = {res['k']}, CD = {res['cd']:.2f}")
    cd_diagram(ranks, res["cd"], label)
mean_ranks = pd.DataFrame(mean_ranks).loc[RANKED]
title("Friedman per metric (decision: Iman-Davenport F)")
display(pd.DataFrame(fr_rows).set_index("metric"))
title("mean ranks (1 = best)")
display(mean_ranks)
if post_parts:
    title(f"post-hoc vs {REF}: z test on mean ranks, Holm over k - 1")
    display(pd.concat(post_parts).set_index(["metric", "method"]))

# %% [markdown]
# ### 9.5 Wilcoxon vs full_voting po zbiorach (test główny, Holm po k - 1)
# Balanced accuracy: mediana różnicy metoda - full_voting; czas na próbkę: mediana ilorazu
# metoda / full_voting (test na logarytmach, < 1 = metoda szybsza). Oba dwustronne.

# %%
note = st.power_note(N_DS, len(others), ALPHA)
if note:
    print(f"warning: {note}")
piv = q.groupby(["dataset", "method"])["bal_accuracy"].median().unstack()[METHODS]
wb = st.wilcoxon_vs_control(piv, REF, ALPHA).set_index("method")
wil = pd.DataFrame({"d_bal_acc_med": wb["effect"], "p_bal_acc_holm": wb["p_holm"],
                    "better_bal_acc": wb["better"]})
for mode in MODES:
    t = (df[df["mode"] == mode].groupby(["dataset", "method"])["ms_per_sample"].median()
         .unstack()[METHODS])
    wt = st.wilcoxon_vs_control(t, REF, ALPHA, higher_better=False, log=True).set_index("method")
    wil[f"time_ratio_{mode}"] = wt["effect"]
    wil[f"p_time_holm_{mode}"] = wt["p_holm"]
    wil[f"better_time_{mode}"] = wt["better"]
wil = wil.loc[others]
title(f"Wilcoxon signed-rank vs {REF} over datasets (N = {N_DS}, Holm per column)")
display(wil)

# %% [markdown]
# ## 10. Podsumowanie

# %%
summ = pd.DataFrame(index=pd.Index(others, name="method"))
for c in TOST_METRICS:
    o = overall[overall["metric"] == c].set_index("method")
    summ[f"d_{c}_pp"] = (o["mean"] * 100).round(3)
    summ[f"d_{c}_ci{round((1 - 2 * ALPHA) * 100)}"] = [f"[{lo * 100:.2f}, {hi * 100:.2f}]"
                           for lo, hi in zip(o["ci_lo"], o["ci_hi"])]
    summ[f"tost_{c}"] = o["verdict"]
    summ[f"equiv_ds_{c}"] = o["datasets_equiv"].astype(str) + f"/{len(DATASETS)}"
summ["mcnemar_sig_passes"] = mcn["significant"].astype(str) + "/" + mcn["passes"].astype(str)
summ["mcnemar_reject_all"] = mcn["reject_all"].astype(str) + f"/{N_DS}"
summ["wilcoxon_bal_acc"] = wil["better_bal_acc"].replace("", "n.s.")
for c in ["agree_full", "agree_full_bal", "agree_full_min"]:
    summ[f"{c}_med"] = q.groupby("method")[c].median()
summ["agree_full_min_run"] = q.groupby("method")["agree_full"].min()
if len(pi_tests):
    summ["pi_violations"] = (pi_tests["violations"].astype(str) + "/"
                             + pi_tests["passes"].astype(str))
for mode in MODES:
    dm = df[df["mode"] == mode].groupby("method")
    summ[f"speedup_{mode}"] = [f"{a:.2f} ± {b:.2f}" for a, b in zip(
        dm["speedup_vs_full"].median().loc[others], dm["speedup_vs_full"].std().loc[others])]
summ["trees_frac"] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(
    q.groupby("method")["trees_frac"].median().loc[others],
    q.groupby("method")["trees_frac"].std().loc[others])]
summ = summ.join(mean_ranks.add_prefix("rank "))
title(f"summary vs {REF} ({RESULTS_FILE.name}, seeds {sorted(raw['seed'].unique().tolist())}"
      f"{f', {FOLDS} folds' if FOLDS else ''})")
display(summ.T)
