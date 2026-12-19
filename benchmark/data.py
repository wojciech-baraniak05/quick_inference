"""Zbiory danych, podziały na część uczącą i testową oraz trening lasu (albo baggingu modeli
liniowych / małych sieci) do benchmarku."""
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.typing import ArrayLike, NDArray
from sklearn.base import ClassifierMixin
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from quick_inference.types import FloatArray, Forest, Task

from .paths import DATA_DIR

TASKS: tuple[Task, ...] = get_args(Task)
IntIndex = NDArray[np.intp]             # indeksy wierszy zbioru
# model zespołu poza lasem losowym ([forest] model): bagging regresji logistycznej, liniowego
# SVM albo sieci MLP o warstwach ukrytych N, M, ... (np. "bagging_mlp16x8")
BAGGING_MODEL = re.compile(r"^bagging_(lr|linsvc|mlp\d+(x\d+)*)$")
# domyślny udział cech losowanych dla każdego członka baggingu ([forest] bag_max_features)
BAG_MAX_FEATURES = 0.7
# wagi klas członka baggingu (modele liniowe): None = bez wag; "balanced_subsample" nie ma
# odpowiednika, bo "balanced" i tak liczy wagi z próbki bootstrapowej członka
BAGGING_CLASS_WEIGHTS = (None, "balanced")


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


def base_estimator(model: str, seed: int | None = None,
                   class_weight: str | None = None) -> ClassifierMixin:
    """Model bazowy członka baggingu z nazwy modelu (BAGGING_MODEL): "bagging_lr" ->
    LogisticRegression, "bagging_linsvc" -> LinearSVC, "bagging_mlp<N>[x<M>...]" ->
    MLPClassifier z warstwami ukrytymi (N, M, ...), batch_size = 512 i early_stopping (10%
    próbki członka na walidację, więc każda klasa musi mieć w niej co najmniej 2 próbki). Nieznana nazwa -> ValueError (config.py
    sprawdza nią klucz model). seed ustawia random_state sieci; BaggingClassifier i tak nadaje
    każdemu członkowi własne ziarno.

    class_weight (BAGGING_CLASS_WEIGHTS): None albo "balanced", przekazane modelowi liniowemu.
    Członek uczy się na swojej próbce bootstrapowej, więc "balanced" liczy wagi z niej (jak
    "balanced_subsample" lasu); MLPClassifier nie ma class_weight, więc sieć z wagami albo
    inna wartość -> ValueError (config.py sprawdza tym kombinacje model x class_weight)."""
    match = BAGGING_MODEL.match(model) if isinstance(model, str) else None
    if match is None:
        raise ValueError(f'unknown model {model!r}, expected "rf", "bagging_lr", '
                         f'"bagging_linsvc" or "bagging_mlp<N>[x<M>...]" (e.g. "bagging_mlp16x8")')
    if class_weight not in BAGGING_CLASS_WEIGHTS:
        raise ValueError(f'model {model!r}: class_weight must be "none" or "balanced" '
                         f'(each member is weighted on its own bootstrap sample, as '
                         f'"balanced_subsample" in a forest), got {class_weight!r}')
    kind = match.group(1)
    if kind == "lr":
        return LogisticRegression(max_iter=1000, class_weight=class_weight)
    if kind == "linsvc":
        return LinearSVC(class_weight=class_weight)
    if class_weight is not None:
        raise ValueError(f'model {model!r}: MLPClassifier has no class_weight, '
                         f'use class_weight = "none" (got {class_weight!r})')
    sizes = tuple(int(n) for n in kind.removeprefix("mlp").split("x"))
    if min(sizes) < 1:
        raise ValueError(f"model {model!r}: hidden layer sizes must be positive, got {sizes}")
    # early_stopping: stop, gdy wynik na 10% próbki członka (stratyfikowane) nie rośnie przez
    # 10 epok; ok. 7x krótszy trening niż do tol = 1e-4 na stracie uczącej (docs/Decyzje
    # projektowe.md). Działa tylko z solverem adam / sgd, lbfgs by je zignorował.
    # batch_size = 512 zamiast domyślnych 200: przy małej sieci krok adama to głównie narzut
    # Pythona, więc mniej kroków na epokę skraca trening (docs/Decyzje projektowe.md)
    return MLPClassifier(hidden_layer_sizes=sizes, max_iter=500, early_stopping=True,
                         batch_size=512, random_state=seed)


def train_forest(X_train: ArrayLike, y_train: ArrayLike, n_trees: int,
                 max_depth: int | None = None, seed: int | None = None,
                 task: Task = "classification", class_weight: str | None = None,
                 model: str | None = None,
                 bag_max_features: float | None = None) -> Forest | BaggingClassifier:
    """Las klasyfikacyjny albo, dla task="regression", regresyjny. class_weight (tylko
    klasyfikacja): None albo "balanced" / "balanced_subsample" jak w RandomForestClassifier.

    model (tylko klasyfikacja, bez max_depth): None = las losowy, inaczej BaggingClassifier
    n_trees członków make_pipeline(StandardScaler(), base_estimator(model, seed, class_weight)),
    każdy na próbce bootstrapowej i losowym udziale bag_max_features cech (None ->
    BAG_MAX_FEATURES); class_weight trafia wtedy do modelu bazowego (base_estimator)."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}, expected one of {TASKS}")
    if model is not None:
        if task != "classification" or max_depth is not None:
            raise ValueError(f"model {model!r} is a classification ensemble without max_depth "
                             f"(got task={task!r}, max_depth={max_depth!r})")
        member = make_pipeline(StandardScaler(), base_estimator(model, seed, class_weight))
        ensemble = BaggingClassifier(
            member, n_estimators=n_trees,
            max_features=BAG_MAX_FEATURES if bag_max_features is None else bag_max_features,
            random_state=seed, n_jobs=-1)
        ensemble.fit(X_train, y_train)
        ensemble.set_params(n_jobs=None)        # jak las niżej: predykcja w jednym wątku
        return ensemble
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
