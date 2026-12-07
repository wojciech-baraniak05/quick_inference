"""Dane wejściowe analizy: wybrane metody, zbiory, metryki przebiegów i czasy predykcji.

Plik zgodności ma ~17 GB po wczytaniu do pandas, więc czytamy go las po lesie
(benchmark.storage.iter_runs) i z tablic y_true / y_pred / n_used zostawiamy same liczniki
na (las, metoda). Liczniki trzymamy w cache/ (dla wszystkich metod pliku), a metryki liczymy
z nich tylko dla wybranych wariantów (METHODS) i pełnego lasu.

Jednostką porównania jest wariant (metoda o konkretnych opcjach), nie rodzina: rodzina
(method_type) służy tylko do grupowania kolorów na wykresach."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from benchmark.paths import DATA_DIR, GENERATED_DIR
from benchmark.storage import iter_runs, read_identity

FULL = "full_voting"                # pełny las (głosowanie twarde): odniesienie porównań
SKLEARN = "rf_sklearn"              # rf.predict (głosowanie miękkie)
FAMILIES = {"ib_pruning": "IB", "hyper": "HYPER", "glee": "GLEE", "margin": "MARGIN",
            "margin_pi": "MARGIN_PI", "margin_wc": "MARGIN_WC", "own": "OWN"}
FAMILY_ORDER = list(FAMILIES.values())
# analizowane warianty (pi = 0.98, kolejność drzew "fixed", kalibracja out-of-bag);
# kolejność listy = kolejność w tabelach i na wykresach
METHODS = ["IB_pi98",
           "HYPER_pi98", "HYPER_pi98_bal",                                # prior_balance
           "OWN_lam0.25_pi98", "OWN_lam0.5_pi98", "OWN_lam0.75_pi98",     # lambda, bez GLEE
           "GLEE_pi98",                                                   # min_votes = 15
           "MARGIN_k-1", "MARGIN_k0", "MARGIN_k1", "MARGIN_k2",           # k
           "MARGINWC_k2_norm"]                                            # WC, reguła normal
PROPOSED = "OWN_lam0.5_pi98"        # metoda własna: porównania parami są względem niej
CELL = ["dataset", "class_weight"]                       # komórka: zbiór i wariant lasu
FOREST = [*CELL, "seed", "fold", "train_set"]            # las = jeden przebieg benchmarku


# ------------------------------------------------------------------------------------------
# zbiory
# ------------------------------------------------------------------------------------------
def datasets(results: Path) -> pd.DataFrame:
    """Wiersz na zbiór: typ (synthetic / real), n, p, etykieta i udział klasy
    mniejszościowej, czynniki generowania zbiorów syntetycznych (manifest.csv)."""
    ids = pd.read_parquet(results, columns=["dataset", "dataset_path", "drop_columns"])
    manifest_path = GENERATED_DIR / "manifest.csv"
    manifest = (pd.read_csv(manifest_path).set_index("name")["params"]
                if manifest_path.exists() else pd.Series(dtype=str))
    rows = []
    for _, r in ids.drop_duplicates("dataset").iterrows():
        path = DATA_DIR / r["dataset_path"]
        dropped = list(r["drop_columns"]) if r["drop_columns"] is not None else []
        features = [c for c in pq.read_schema(path).names if c != "target" and c not in dropped]
        target = pq.read_table(path, columns=["target"]).column("target").to_numpy()
        labels, counts = np.unique(target, return_counts=True)
        row = {"dataset": r["dataset"],
               "type": "synthetic" if r["dataset_path"].startswith("generated/") else "real",
               "n": len(target), "p": len(features),
               "minority_label": labels[counts.argmin()],
               "minority_share": counts.min() / counts.sum()}
        if r["dataset"] in manifest.index:
            params = json.loads(manifest[r["dataset"]])
            row.update(n_informative=params.get("n_informative"),
                       label_noise=params.get("flip_y", 0.01),          # domyślne sklearn
                       class_sep=params.get("class_sep", 1.0),
                       outliers=str(params["outliers"]) if "outliers" in params else None)
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# liczniki z pliku wyników
# ------------------------------------------------------------------------------------------
def forest_counts(frame: pd.DataFrame, positive: object) -> list[dict]:
    """Liczniki każdej metody jednego lasu (klasa pozytywna = mniejszościowa zbioru):
    poprawne, macierz pomyłek, zgodne z full_voting, suma n_used, próbki po wszystkich
    T drzewach i niezgodne wśród nich (kontrola poprawności)."""
    full = frame[frame["method"] == FULL].iloc[0]
    y_true, y_full = np.asarray(full["y_true"]), np.asarray(full["y_pred"])
    cw = full["class_weight"]
    key = {"dataset": full["dataset"], "class_weight": "none" if pd.isna(cw) else cw,
           "seed": int(full["seed"]), "fold": int(full["fold"]),
           "train_set": full["train_set"]}
    rows = []
    for _, r in frame.iterrows():
        y, used = np.asarray(r["y_pred"]), np.asarray(r["n_used"])
        agree, all_trees = y == y_full, used == r["T"]
        rows.append({**key, "method": r["method"], "method_type": r["method_type"],
                     "params": r["params"], "pi": r["pi"], "T": int(r["T"]),
                     "n_train": int(r["n_train"]), "n": len(y),
                     "y_true_same": np.array_equal(np.asarray(r["y_true"]), y_true),
                     "correct": int((y == y_true).sum()),
                     "correct_full": int((y_full == y_true).sum()),
                     "tp": int(((y == positive) & (y_true == positive)).sum()),
                     "fp": int(((y == positive) & (y_true != positive)).sum()),
                     "fn": int(((y != positive) & (y_true == positive)).sum()),
                     "tn": int(((y != positive) & (y_true != positive)).sum()),
                     "n_agree": int(agree.sum()), "trees_sum": int(used.sum()),
                     "trees_min": int(used.min()),
                     "dis_all_trees": int((all_trees & ~agree).sum())})
    return rows


def counts(results: Path, minority: dict, cache: Path, rebuild: bool) -> pd.DataFrame:
    """Liczniki całego pliku (wiersz na las i metodę), z cache/, gdy jest nowszy od pliku
    wyników i nie podano rebuild."""
    if cache.exists() and cache.stat().st_mtime > results.stat().st_mtime and not rebuild:
        print(f"using cached counts: {cache}")
        return pd.read_parquet(cache)
    print(f"reading {results} forest by forest")
    columns = ["mode", "method", "method_type", "params", "pi", "y_true", "y_pred", "n_used"]
    rows = []
    for frame in iter_runs(results, columns=columns):
        frame = frame[frame["mode"] == "batch"]
        rows += forest_counts(frame, minority[frame["dataset"].iloc[0]])
    table = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cache, index=False)
    return table


# ------------------------------------------------------------------------------------------
# metody i metryki
# ------------------------------------------------------------------------------------------
def variants(c: pd.DataFrame) -> pd.DataFrame:
    """Wiersz na metodę: jej rodzina (etykieta z FAMILIES, None dla pełnego lasu)."""
    first = c.drop_duplicates("method")
    return pd.DataFrame({"method": first["method"],
                         "family": first["method_type"].map(FAMILIES)})


def selected(c: pd.DataFrame) -> pd.DataFrame:
    """Liczniki tylko wybranych wariantów i pełnego lasu, na lesie z całej części uczącej
    (wybrane warianty kalibrują się out-of-bag). Brak któregoś wariantu w pliku = błąd."""
    missing = [m for m in METHODS if m not in set(c["method"])]
    if missing:
        raise ValueError(f"methods missing from the results file: {missing}")
    return c[c["method"].isin([*METHODS, FULL]) & (c["train_set"] == "train")]


def run_metrics(c: pd.DataFrame, ds: pd.DataFrame) -> pd.DataFrame:
    """Metryki przebiegu wybranych wariantów i pełnego lasu (wiersz na las i metodę):
    acc, acc_full, d_acc = acc - acc_full, agree (zgodność z pełnym lasem), dis = 1 - agree,
    wr = 1 - średnie n_used / T (work reduction), bal_acc, mcc i ich różnice z pełnym lasem."""
    c = selected(c)
    m = c.merge(variants(c), on="method").merge(ds[["dataset", "type"]], on="dataset")
    m["acc"] = m["correct"] / m["n"]
    m["acc_full"] = m["correct_full"] / m["n"]
    m["d_acc"] = m["acc"] - m["acc_full"]
    m["agree"] = m["n_agree"] / m["n"]
    m["dis"] = 1 - m["agree"]
    m["wr"] = 1 - m["trees_sum"] / (m["T"] * m["n"])
    m["bal_acc"] = (m["tp"] / (m["tp"] + m["fn"]) + m["tn"] / (m["tn"] + m["fp"])) / 2
    tp, fp, fn, tn = (m[x].astype(float) for x in ["tp", "fp", "fn", "tn"])
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    m["mcc"] = ((tp * tn - fp * fn) / denominator.where(denominator > 0)).fillna(0.0)
    m["test_train_ratio"] = m["n"] / m["n_train"]
    full = m[m["method"] == FULL].set_index(FOREST)[["bal_acc", "mcc"]]
    m = m.join(full.add_suffix("_full"), on=FOREST)
    m["d_bal_acc"] = m["bal_acc"] - m["bal_acc_full"]
    m["d_mcc"] = m["mcc"] - m["mcc_full"]
    return m


# ------------------------------------------------------------------------------------------
# czasy predykcji
# ------------------------------------------------------------------------------------------
def speed(results: Path) -> pd.DataFrame:
    """Czasy z pliku celu CZAS (configs/time/binary/real.toml: time_s = mediana z n_repeats
    uruchomień). Wiersz na (scenariusz, las, metoda) dla wybranych wariantów, pełnego lasu
    i rf_sklearn: speedup = czas full_voting / czas metody na tym samym lesie i scenariuszu,
    us_per_sample = czas na próbkę w mikrosekundach (batch: n_test próbek, online: n_online)."""
    t = read_identity(results, extra=["time_s"])
    missing = [m for m in METHODS if m not in set(t["method"])]
    if missing:
        raise ValueError(f"methods missing from the timing file: {missing}")
    t = t[t["method"].isin([*METHODS, FULL, SKLEARN])].copy()
    key = ["mode", *CELL, "seed", "fold", "train_set"]
    t["class_weight"] = t["class_weight"].fillna("none")
    full = t[t["method"] == FULL].set_index(key)["time_s"].rename("time_full")
    t = t.join(full, on=key)
    t["speedup"] = t["time_full"] / t["time_s"]
    n = np.where(t["mode"] == "online", t["n_online"], t["n_test"])    # n_online <= n_test
    t["us_per_sample"] = t["time_s"] / n * 1e6
    return t[[*key, "method", "time_s", "time_full", "speedup", "us_per_sample"]]
