"""Dane wspólne dla zadań: opis analizy (Setup), właściwości zbiorów, liczniki z pliku wyników
czytane las po lesie (z cache) i czasy predykcji."""
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from benchmark.paths import DATA_DIR, GENERATED_DIR
from benchmark.storage import iter_runs, read_identity

SKLEARN = "rf_sklearn"                                   # rf.predict: tylko w T6
# wariant lasu: kolumny przebiegu z etykietą lasu domyślnego (pusta wartość w pliku wyników,
# także w plikach sprzed kolumny): las losowy bez wag klas. bag_max_features jako tekst ("0.7"),
# żeby kolumna miała jeden typ
DEFAULT_VARIANT = {"class_weight": "none", "model": "rf", "bag_max_features": "none"}
VARIANT = list(DEFAULT_VARIANT)
CELL = ["dataset", *VARIANT]                             # komórka: zbiór i wariant lasu
FOREST = [*CELL, "seed", "fold", "train_set"]            # las = jeden przebieg benchmarku


def variant_label(column: str, value: object) -> str:
    """Wartość kolumny wariantu lasu (VARIANT) w analizie: pusta -> etykieta lasu domyślnego,
    bag_max_features jako tekst ("0.7")."""
    if value is None or pd.isna(value):
        return DEFAULT_VARIANT[column]
    return f"{value:g}" if column == "bag_max_features" else str(value)


def fill_variants(t: pd.DataFrame) -> pd.DataFrame:
    """t z kolumnami VARIANT jako etykietami (variant_label); brakująca kolumna (starszy plik
    wyników) = las domyślny."""
    t = t.copy()
    for column in VARIANT:
        values = t[column] if column in t.columns else pd.Series(None, index=t.index)
        t[column] = [variant_label(column, v) for v in values]
    return t


def is_default_forest(t: pd.DataFrame) -> pd.Series:
    """Maska wierszy lasu domyślnego (DEFAULT_VARIANT): tylko on wchodzi do testów między
    zbiorami. Kolumny, której w t nie ma (np. CSV sprzed niej), nie sprawdza."""
    mask = pd.Series(True, index=t.index)
    for column, value in DEFAULT_VARIANT.items():
        if column in t.columns:
            mask &= t[column].astype(str) == value
    return mask


def variant_suffix(cell: pd.Series) -> str:
    """Dopisek wariantu lasu do tytułu komórki: "" dla lasu domyślnego, inaczej np.
    " (balanced)" albo " (bagging_lr, mf 0.7)"."""
    parts = []
    if str(cell.get("model", "rf")) != "rf":
        parts.append(f"{cell['model']}, mf {cell['bag_max_features']}")
    if str(cell.get("class_weight", "none")) != "none":
        parts.append(str(cell["class_weight"]))
    return f" ({', '.join(parts)})" if parts else ""


@dataclass(frozen=True)
class Setup:
    """Czym zadania się różnią.

    full: pełny las (odniesienie); methods: analizowane warianty w kolejności tabel;
    proposed: metoda własna, względem której są porównania parami; metrics: kolumny T2;
    bounded: te z nich, które dostają przedział BCa (pozostałe: Nadeau-Bengio);
    quality: różnica jakości z pełnym lasem; tests: metryka testów -> większa lepsza?;
    distance: metryka testów, w której pełny las ma zawsze 0, więc nie bierze udziału w rangach."""
    full: str
    methods: list[str]
    proposed: str
    metrics: list[str]
    bounded: set[str]
    quality: str
    tests: dict[str, bool]
    distance: str


# ------------------------------------------------------------------------------------------
# zbiory
# ------------------------------------------------------------------------------------------
def dataset_table(results: Path, generator: Callable[[dict], dict]) -> pd.DataFrame:
    """Wiersz na zbiór: typ (synthetic / real), n, p i czynniki generowania zbiorów
    syntetycznych (generator: parametry z manifest.csv -> kolumny). Gdy pliku zbioru nie ma na
    dysku, n pochodzi z pliku wyników (część ucząca + testowa), a p jest puste."""
    ids = read_identity(results)
    manifest_path = GENERATED_DIR / "manifest.csv"
    manifest = (pd.read_csv(manifest_path).set_index("name")["params"]
                if manifest_path.exists() else pd.Series(dtype=str))
    rows, no_file = [], []
    for _, r in ids[ids["train_set"] == "train"].drop_duplicates("dataset").iterrows():
        path = DATA_DIR / r["dataset_path"]
        row = {"dataset": r["dataset"],
               "type": "synthetic" if r["dataset_path"].startswith("generated/") else "real",
               "n": int(r["n_train"] + r["n_test"]), "p": None}
        if path.exists():
            dropped = r["drop_columns"] if isinstance(r["drop_columns"], str) else ""
            not_features = {"target", *dropped.split(",")}
            row["n"] = pq.read_metadata(path).num_rows
            row["p"] = sum(c not in not_features for c in pq.read_schema(path).names)
        else:
            no_file.append(r["dataset"])
        if r["dataset"] in manifest.index:
            row.update(generator(json.loads(manifest[r["dataset"]])))
        rows.append(row)
    if no_file:
        print(f"  WARNING: dataset files not on disk, number of features unknown: {no_file}")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# liczniki z pliku wyników
# ------------------------------------------------------------------------------------------
def counts(results: Path, forest_counts: Callable[[pd.DataFrame], list[dict]], cache: Path,
           rebuild: bool) -> pd.DataFrame:
    """Liczniki całego pliku (wiersz na las i metodę; forest_counts: ramka jednego lasu ->
    wiersze), z cache, gdy jest nowszy od pliku wyników i nie podano rebuild."""
    # cache sprzed kolumn wariantu lasu (model, bag_max_features) jest liczony od nowa
    fresh = (cache.exists() and cache.stat().st_mtime > results.stat().st_mtime
             and set(FOREST) <= set(pq.read_schema(cache).names))
    if fresh and not rebuild:
        print(f"using cached counts: {cache}")
        return pd.read_parquet(cache)
    print(f"reading {results} forest by forest")
    columns = ["mode", "method", "method_type", "params", "pi", "delta",
               "y_true", "y_pred", "n_used"]
    rows = []
    for frame in iter_runs(results, columns=columns):
        rows += forest_counts(frame[frame["mode"] == "batch"])
    table = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cache, index=False)
    return table


def forest_key(full: pd.Series) -> dict:
    """Kolumny FOREST z wiersza pełnego lasu (wariant lasu: variant_label)."""
    return {"dataset": full["dataset"],
            **{column: variant_label(column, full.get(column)) for column in VARIANT},
            "seed": int(full["seed"]), "fold": int(full["fold"]),
            "train_set": full["train_set"]}


def method_overview(c: pd.DataFrame, setup: Setup, trees: int) -> pd.DataFrame:
    """Każda metoda pliku na lasach z trees drzewami: na ilu zbiorach ma wyniki i czy wchodzi
    do analizy."""
    c = c[c["T"] == trees]
    out = (c.groupby(["method", "train_set"], sort=False)["dataset"].nunique()
           .rename("n_datasets").reset_index())
    out["all_datasets"] = out["n_datasets"] == c["dataset"].nunique()
    out["analysed"] = out["method"].isin([*setup.methods, setup.full]) & (out["train_set"] == "train")
    return out


def selected(c: pd.DataFrame, setup: Setup, trees: int) -> pd.DataFrame:
    """Liczniki wybranych wariantów i pełnego lasu na lasach z trees drzewami, uczonych na całej
    części uczącej. Testy rang wymagają każdej metody na każdym zbiorze, więc brak = błąd."""
    c = c[(c["T"] == trees) & (c["train_set"] == "train")]
    if c.empty:
        raise ValueError(f"no forests with {trees} trees in the results file")
    n_cells = len(c[CELL].drop_duplicates())
    for method in [*setup.methods, setup.full]:
        n = len(c.loc[c["method"] == method, CELL].drop_duplicates())
        if n < n_cells:
            raise ValueError(f"{method}: results on {n} of {n_cells} datasets "
                             f"(forests with {trees} trees); remove it from METHODS")
    return c[c["method"].isin([*setup.methods, setup.full])]


# ------------------------------------------------------------------------------------------
# czasy predykcji
# ------------------------------------------------------------------------------------------
def speed(results: Path, setup: Setup, trees: int | None = None) -> pd.DataFrame:
    """Wiersz na (scenariusz, las, metoda) dla wybranych wariantów, pełnego lasu i rf_sklearn:
    speedup = czas pełnego lasu / czas metody na tym samym lesie i scenariuszu, us_per_sample =
    czas na próbkę w mikrosekundach (batch: n_test próbek, online: n_online). trees: tylko lasy
    z tyloma drzewami, uczone na całej części uczącej."""
    t = read_identity(results, extra=["time_s"])
    if trees is not None:
        t = t[(t["T"] == trees) & (t["train_set"] == "train")]
    missing = [m for m in setup.methods if m not in set(t["method"])]
    if missing:
        raise ValueError(f"methods missing from the timing file: {missing}")
    t = t[t["method"].isin([*setup.methods, setup.full, SKLEARN])].copy()
    if t["n_repeats"].max() == 1:
        print("  WARNING: timing file with n_repeats = 1 (single measurements)")
    key = ["mode", *CELL, "seed", "fold", "train_set"]
    t = fill_variants(t)
    full = t[t["method"] == setup.full].set_index(key)["time_s"].rename("time_full")
    t = t.join(full, on=key)
    t["speedup"] = t["time_full"] / t["time_s"]
    n = np.where(t["mode"] == "online", t["n_online"], t["n_test"])    # n_online <= n_test
    t["us_per_sample"] = t["time_s"] / n * 1e6
    return t[[*key, "method", "time_s", "time_full", "speedup", "us_per_sample"]]
