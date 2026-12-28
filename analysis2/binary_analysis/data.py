"""Dane wejściowe analizy: wybrane metody, zbiory i metryki przebiegów.

Plik zgodności ma ~17 GB po wczytaniu do pandas, więc czytamy go las po lesie
(analysis2.common.data.counts) i z tablic y_true / y_pred / n_used zostawiamy same liczniki
na (las, metoda). Liczniki trzymamy w cache/ (dla wszystkich metod pliku), a metryki liczymy
z nich tylko dla wybranych wariantów (METHODS) i pełnego lasu.

Jednostką porównania jest wariant (metoda o konkretnych opcjach), nie rodzina: rodzina
(method_type) służy tylko do grupowania kolorów na wykresach."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from analysis2.common.data import FOREST, Setup, forest_key
from benchmark.paths import DATA_DIR, GENERATED_DIR

FULL = "full_voting"                # pełny las (głosowanie twarde): odniesienie porównań
FAMILIES = {"ib_pruning": "IB", "hyper": "HYPER", "glee": "GLEE", "margin": "MARGIN",
            "margin_pi": "MARGIN_PI", "margin_wc": "MARGIN_WC", "own": "OWN",
            "softmax": "SOFTMAX"}
FAMILY_ORDER = list(FAMILIES.values())
# analizowane warianty (pi = 0.98, kolejność drzew "fixed", kalibracja out-of-bag);
# kolejność listy = kolejność w tabelach i na wykresach
METHODS = ["IB_pi98",
           "HYPER_pi98", "HYPER_pi98_bal",                                # prior_balance
           "OWN_lam0.25_pi98", "OWN_lam0.5_pi98", "OWN_lam0.75_pi98",     # lambda, bez GLEE
           "GLEE_pi98",                                                   # min_votes = 15
           "MARGIN_k-1", "MARGIN_k0", "MARGIN_k1", "MARGIN_k2",           # k
           "MARGINWC_k2_norm",                                            # WC, reguła normal
           "SOFTMAX_pi98"]                                                # beta z out-of-bag
PROPOSED = "OWN_lam0.5_pi98"        # metoda własna: porównania parami są względem niej
SETUP = Setup(full=FULL, methods=METHODS, proposed=PROPOSED,
              metrics=["acc", "d_acc", "bal_acc", "d_bal_acc", "mcc", "d_mcc",
                       "agree", "wr", "dis"],
              bounded={"wr", "dis"}, quality="d_acc",
              tests={"wr": True, "d_acc": True, "dis": False}, distance="dis")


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
    key = forest_key(full)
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
