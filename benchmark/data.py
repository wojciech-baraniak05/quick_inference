"""Zbiory danych, podziały na część uczącą i testową oraz trening lasu do benchmarku."""
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.typing import ArrayLike, NDArray
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from quick_inference.types import FloatArray, Forest, Task

from .paths import DATA_DIR

TASKS: tuple[Task, ...] = get_args(Task)
IntIndex = NDArray[np.intp]             # indeksy wierszy zbioru


def find_datasets(paths: Iterable[str]) -> list[Path]:
    """Pliki .parquet ze ścieżek względem data/ (folder = wszystkie pliki w nim)."""
    files: list[Path] = []
    for s in paths:
        p = DATA_DIR / s
        if p.is_dir():
            files += sorted(p.glob("*.parquet"))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"dataset not found: {p}")
    return files


def dataset_path(path: str | Path) -> str:
    """Ścieżka zbioru do pliku wyników: względem data/ (np. "generated/binary/imbalanced.parquet"),
    a dla pliku spoza data/ bezwzględna. Odróżnia zbiory o tej samej nazwie z różnych folderów."""
    path = Path(path).resolve()
    return (path.relative_to(DATA_DIR) if path.is_relative_to(DATA_DIR) else path).as_posix()


def dropped_columns(path: str | Path, drop_columns: Iterable[str]) -> list[str]:
    """Kolumny z drop_columns, które load_dataset faktycznie pominie w tym pliku (bez
    wczytywania danych, ze schematu Parquet)."""
    names = set(pq.read_schema(path).names)
    return [c for c in drop_columns if c in names]


def load_dataset(path: str | Path,
                 drop_columns: Iterable[str] = ()) -> tuple[FloatArray, NDArray[Any]]:
    """(X, y) z pliku .parquet: cechy to wszystkie kolumny poza target i poza drop_columns
    (kolumny dodatkowe, np. year i CO w gas_turbine; brak takiej kolumny nie jest błędem),
    kolumny nieliczbowe są zamieniane na kody całkowite."""
    df = pd.read_parquet(path)
    features = df.drop(columns="target").drop(columns=list(drop_columns), errors="ignore")
    for c in features.select_dtypes(exclude="number").columns:
        features[c] = features[c].astype("category").cat.codes
    return features.to_numpy(dtype=float), df["target"].to_numpy()


def can_stratify(y: ArrayLike, task: Task, folds: int = 0) -> bool:
    """Czy podziały zbioru są stratyfikowane: w klasyfikacji tak, o ile każda klasa ma co
    najmniej max(folds, 2) próbek (inaczej StratifiedKFold / train_test_split odmawiają);
    w regresji nie."""
    if task != "classification":
        return False
    _, counts = np.unique(np.asarray(y), return_counts=True)
    return bool(counts.min() >= max(folds, 2))


def make_splits(y: ArrayLike, seed: int, folds: int = 0, test_size: float = 0.3,
                stratified: bool = False) -> Iterator[tuple[int, IntIndex, IntIndex]]:
    """Podziały jednego seeda: (fold, indeksy uczące, indeksy testowe).

    folds = 0: jeden podział train/test z udziałem testu test_size (fold = 0). folds = K >= 2:
    K-fold, w którym każda próbka jest w zbiorze testowym dokładnie raz. stratified: proporcje
    klas y zachowane w każdym zbiorze testowym (can_stratify). Indeksy testowe są losowo
    permutowane (ziarno (seed, fold)): KFold zwraca je posortowane, a scenariusz online bierze
    pierwsze n_online próbek, więc bez permutacji byłyby to pierwsze wiersze pliku."""
    y = np.asarray(y)
    idx = np.arange(len(y))
    strata = y if stratified else None
    if folds:
        cv = (StratifiedKFold if stratified else KFold)(n_splits=folds, shuffle=True,
                                                         random_state=seed)
        parts = list(cv.split(idx, strata))
    else:
        parts = [tuple(train_test_split(idx, test_size=test_size, random_state=seed,
                                        stratify=strata))]
    for fold, (train, test) in enumerate(parts):
        order = np.random.default_rng([seed, fold]).permutation(len(test))
        yield fold, np.asarray(train), np.asarray(test)[order]


def val_split(train_idx: IntIndex, y: ArrayLike, val_size: float, test_size: float, seed: int,
              stratified: bool = False) -> tuple[IntIndex, IntIndex]:
    """(indeksy uczące lasu, indeksy walidacyjne) z części uczącej train_idx: część
    walidacyjna to val_size CAŁEGO zbioru (dlatego dzielona przez 1 - test_size), las jej nie
    widzi."""
    y = np.asarray(y)
    fit, val = train_test_split(train_idx, test_size=val_size / (1 - test_size),
                                random_state=seed,
                                stratify=y[train_idx] if stratified else None)
    return np.asarray(fit), np.asarray(val)


def train_forest(X_train: ArrayLike, y_train: ArrayLike, n_trees: int,
                 max_depth: int | None = None, seed: int | None = None,
                 task: Task = "classification", class_weight: str | None = None) -> Forest:
    """Las klasyfikacyjny albo, dla task="regression", regresyjny. class_weight (tylko
    klasyfikacja): None albo "balanced" / "balanced_subsample" jak w RandomForestClassifier."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}, expected one of {TASKS}")
    if task == "regression":
        if class_weight is not None:
            raise ValueError("class_weight applies to classification forests only")
        rf = RandomForestRegressor(n_estimators=n_trees, max_depth=max_depth,
                                   random_state=seed, n_jobs=-1)
    else:
        rf = RandomForestClassifier(n_estimators=n_trees, max_depth=max_depth,
                                    class_weight=class_weight, random_state=seed, n_jobs=-1)
    rf.fit(X_train, y_train)
    # trening równolegle, predykcja w jednym wątku: uczciwe porównanie czasu z metodami,
    # które odpytują drzewa po kolei
    rf.set_params(n_jobs=None)
    return rf
