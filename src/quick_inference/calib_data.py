"""Dane kalibracji: predykcje lasu na próbkach, których drzewo nie widziało przy uczeniu -
out-of-bag na danych uczących (calib="oob") albo na zbiorze walidacyjnym, którego las nie
widział wcale (calib="val"). HYPER i OWN biorą głosy (calibration_votes), metody MARGIN zbiór
z etykietami (calibration_set), SOFTMAX przy calib="val" predykcje drzew (val_predictions),
a przy voting="soft" liście drzew z ich rozkładami klas (calibration_leaf_ids), metody
regresyjne wyjścia out-of-bag (oob_outputs, oob_variance_stats).
Opis: docs/kod/methods/calib_data.md."""
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, RandomForestRegressor

from .base import FitData
from .memo import array_key, forest_memo
from .trees import FastTree, fast_reg_trees, fast_trees, to_float32
from .types import Calib, Features, FloatArray, Forest, IntArray

OOB_PURPOSE = "the out-of-bag calibration (calib='oob')"
VAL_PURPOSE = "calib='val'"


# --- źródło danych według calib --------------------------------------------------------------

def calibration_votes(rf: RandomForestClassifier, calib: Calib, data: FitData,
                      n_max: int | None, owner: str) -> IntArray:
    """votes[n, c]: ile drzew, które nie widziały próbki n, głosuje na klasę c - na co
    najwyżej n_max próbkach uczących (calib="oob", oob_votes) albo walidacyjnych (calib="val",
    val_votes). Brak danych: ValueError z FitData (owner: nazwa metody)."""
    if calib == "val":
        return val_votes(rf, data.val(owner, VAL_PURPOSE), n_max)
    return oob_votes(rf, data.train(owner, OOB_PURPOSE), n_max)


def calibration_set(rf: RandomForestClassifier, calib: Calib, data: FitData,
                    n_max: int | None, owner: str) -> tuple[IntArray, IntArray]:
    """(pred, y): pred[i, n] to indeks klasy drzewa i dla próbki n (-1: drzewo widziało próbkę),
    y[n] indeks klasy prawdziwej - out-of-bag (oob_calibration_set) albo na zbiorze
    walidacyjnym (val_calibration_set)."""
    if calib == "val":
        return val_calibration_set(rf, *data.labelled_val(owner, VAL_PURPOSE), n_max)
    return oob_calibration_set(rf, *data.labelled_train(owner, OOB_PURPOSE), n_max)


def calibration_leaf_ids(rf: RandomForestClassifier, calib: Calib, data: FitData,
                         n_max: int | None, owner: str) -> tuple[NDArray[np.int32], FloatArray]:
    """(ids, table) dla soft votingu: ids[i, n] to wiersz table z rozkładem klas liścia
    drzewa i dla próbki n (-1: drzewo widziało próbkę) - out-of-bag (oob_leaf_ids) albo na
    zbiorze walidacyjnym (val_leaf_ids)."""
    if calib == "val":
        return val_leaf_ids(rf, data.val(owner, VAL_PURPOSE), n_max)
    return oob_leaf_ids(rf, data.train(owner, OOB_PURPOSE), n_max)


def _leaf_ids(parts: Iterable[tuple[FastTree, IntArray, Features]], n: int,
              l: int) -> tuple[NDArray[np.int32], FloatArray]:
    """parts: dla każdego drzewa (drzewo, pozycje próbek, ich cechy). Zwraca (ids, table):
    ids[i, p] = wiersz table z rozkładem klas liścia drzewa i dla próbki p (-1: drzewo jej
    nie ocenia), a table (R, l) ma tylko osiągnięte liście, więc las bez limitu głębokości
    nie daje tabeli wszystkich węzłów."""
    ids, tables = [], []
    base = 0
    for tree, pos, X in parts:
        row = np.full(n, -1, dtype=np.int32)
        if len(pos):
            used, inverse = np.unique(tree.apply(X), return_inverse=True)
            row[pos] = base + inverse
            tables.append(tree.leaf_proba[used])
            base += len(used)
        ids.append(row)
    table = np.concatenate(tables) if tables else np.empty((0, l))
    return np.stack(ids), table


def nonempty_votes(votes: ArrayLike) -> IntArray:
    """Wiersze votes (n, l) z choć jednym głosem (próbka bez drzew OOB odpada); żaden ->
    ValueError."""
    votes = np.asarray(votes)
    votes = votes[votes.sum(axis=1) > 0]
    if len(votes) == 0:
        raise ValueError("no votes to calibrate on (no out-of-bag or validation samples)")
    return votes


def votes_from_predictions(pred: IntArray, l: int) -> IntArray:
    """votes[n, c] = ile drzew głosuje na klasę c dla próbki n (-1 w pred pomijane)."""
    return np.stack([(pred == c).sum(axis=0) for c in range(l)], axis=1)


def _random_rows(n: int, n_max: int | None, seed: int) -> IntArray:
    """Indeksy (rosnąco) co najwyżej n_max losowych spośród n wierszy; None = wszystkie."""
    if n_max is None or n_max >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, n_max, replace=False))


# --- out-of-bag: dane uczące lasu ------------------------------------------------------------

def sample_rows(rf: Forest, X_train: ArrayLike, n_max: int | None = None,
                seed: int = 0) -> IntArray:
    """Indeksy (rosnąco) co najwyżej n_max losowych wierszy X_train; None = wszystkie."""
    n = len(np.asarray(X_train))
    if not rf.bootstrap:
        raise ValueError("out-of-bag votes need a forest with bootstrap=True")
    if getattr(rf, "_n_samples", n) != n:
        raise ValueError(f"X_train has {n} rows, but the forest was trained on {rf._n_samples}")
    return _random_rows(n, n_max, seed)


def oob_predictions(rf: Forest, X_train: ArrayLike,
                    rows: IntArray) -> list[tuple[IntArray, NDArray[Any]]]:
    """Dla każdego drzewa (w kolejności rf.estimators_): pozycje w rows, których drzewo
    nie widziało przy uczeniu, oraz jego predykcje dla tych próbek (indeksy klas,
    a w lesie regresyjnym wartości). Liczone raz na las, wiersze i ich cechy (forest_memo):
    kolejne metody kalibrowane na tych samych danych dostają tę samą listę (tylko do odczytu)."""
    X_train = np.asarray(X_train)
    n = len(X_train)
    X = to_float32(X_train[rows])
    return forest_memo(rf, ("oob_predictions", n, *array_key(rows, X)),
                       lambda: list(_oob_predictions(rf, X, n, rows)))


def _oob_positions(rf: Forest, n: int, rows: IntArray) -> Iterator[tuple[Any, IntArray]]:
    """Dla każdego drzewa (FastTree albo FastRegTree, kolejność rf.estimators_): drzewo
    i pozycje w rows próbek, których nie widziało przy uczeniu (n: liczba próbek uczących)."""
    # indeksy bootstrapu każdego drzewa; generator sklearn nie trzyma ich naraz w pamięci.
    # BaggingClassifier też ma _get_estimators_indices, ale daje pary (cechy, próbki)
    if isinstance(rf, BaggingClassifier):
        bootstrap_indices = rf.estimators_samples_
    elif hasattr(rf, "_get_estimators_indices"):
        bootstrap_indices = rf._get_estimators_indices()
    else:
        bootstrap_indices = rf.estimators_samples_
    trees = fast_reg_trees(rf) if isinstance(rf, RandomForestRegressor) else fast_trees(rf)
    for tree, in_bag in zip(trees, bootstrap_indices):
        yield tree, np.flatnonzero(np.bincount(in_bag, minlength=n)[rows] == 0)


def _oob_predictions(rf: Forest, X: Features, n: int,
                     rows: IntArray) -> Iterator[tuple[IntArray, NDArray[Any]]]:
    for tree, oob in _oob_positions(rf, n, rows):
        yield oob, tree.predict(X[oob])


def oob_votes(rf: RandomForestClassifier, X_train: ArrayLike, n_prior: int | None = None,
              seed: int = 0) -> IntArray:
    """votes[n, i] = ile drzew, które nie widziały próbki n przy uczeniu, głosuje na klasę i."""
    rows = sample_rows(rf, X_train, n_prior, seed)
    votes = np.zeros((len(rows), len(rf.classes_)), dtype=int)
    for oob, pred in oob_predictions(rf, X_train, rows):
        votes[oob, pred] += 1
    return votes


def oob_leaf_ids(rf: RandomForestClassifier, X_train: ArrayLike, n_max: int | None = None,
                 seed: int = 0) -> tuple[NDArray[np.int32], FloatArray]:
    """(ids, table): ids[i, n] to wiersz table z rozkładem klas liścia drzewa i dla próbki
    uczącej n, jeśli drzewo jej nie widziało przy uczeniu, inaczej -1 (kształt (T, n)).
    Liczone raz na las i wiersze (forest_memo, tylko do odczytu)."""
    X_train = np.asarray(X_train)
    n = len(X_train)
    rows = sample_rows(rf, X_train, n_max, seed)
    X = to_float32(X_train[rows])
    return forest_memo(rf, ("oob_leaf_ids", n, *array_key(rows, X)), lambda: _leaf_ids(
        ((tree, oob, X[oob]) for tree, oob in _oob_positions(rf, n, rows)),
        len(rows), len(rf.classes_)))


def oob_variance_stats(rf: RandomForestRegressor, X_train: ArrayLike, n_max: int | None = None,
                       seed: int = 0) -> tuple[FloatArray, FloatArray]:
    """(wariancje, stopnie swobody) dla próbek uczących z co najmniej dwoma drzewami
    out-of-bag: wariancja (z m - 1 w mianowniku) wyjść m drzew, które próbki nie widziały
    przy uczeniu, i m - 1."""
    rows = sample_rows(rf, X_train, n_max, seed)
    count = np.zeros(len(rows))
    mean = np.zeros(len(rows))
    S = np.zeros(len(rows))                         # suma kwadratów odchyleń od średniej
    for oob, y in oob_predictions(rf, X_train, rows):
        count[oob] += 1
        d = y - mean[oob]
        mean[oob] += d / count[oob]
        S[oob] += d * (y - mean[oob])
    ok = count >= 2
    return S[ok] / (count[ok] - 1), count[ok] - 1


def oob_outputs(rf: RandomForestRegressor, X_train: ArrayLike, n_max: int | None = None,
                seed: int = 0) -> FloatArray:
    """out[n, i] = wyjście drzewa i dla próbki uczącej n, jeśli drzewo jej nie widziało przy
    uczeniu, inaczej NaN (float32, kształt (n, T)). Dla próbek testowych wszystkie drzewa są
    "out-of-bag", więc wiersz to próbka z rozkładu wyjść drzew w danym punkcie."""
    rows = sample_rows(rf, X_train, n_max, seed)
    out = np.full((len(rows), len(rf.estimators_)), np.nan, dtype=np.float32)
    for i, (oob, y) in enumerate(oob_predictions(rf, X_train, rows)):
        out[oob, i] = y
    return out


def oob_calibration_set(rf: RandomForestClassifier, X_train: ArrayLike, y_train: ArrayLike,
                        n_calib: int | None = None,
                        seed: int = 0) -> tuple[IntArray, IntArray]:
    """Zbiór kalibracyjny z predykcji out-of-bag: (pred, y), gdzie pred[i, n] to indeks
    klasy drzewa i dla próbki n (-1: drzewo widziało próbkę), a y[n] to klasa prawdziwa."""
    X_train, y_train = np.asarray(X_train), np.asarray(y_train)
    if len(y_train) != len(X_train):
        raise ValueError(f"X_train has {len(X_train)} rows, y_train {len(y_train)}")
    rows = sample_rows(rf, X_train, n_calib, seed)
    y = np.searchsorted(rf.classes_, y_train[rows])
    pred = np.full((len(rf.estimators_), len(rows)), -1, dtype=np.int16)
    for i, (oob, p) in enumerate(oob_predictions(rf, X_train, rows)):
        pred[i, oob] = p
    ok = (pred >= 0).sum(axis=0) >= 2       # margines bez jednego drzewa musi być określony
    return pred[:, ok], y[ok]


# --- zbiór walidacyjny: las go nie widział, więc na każdą próbkę głosują wszystkie drzewa ----

def val_rows(X_val: ArrayLike, n_max: int | None = None, seed: int = 0) -> IntArray:
    """Indeksy (rosnąco) co najwyżej n_max losowych wierszy X_val; None = wszystkie."""
    n = len(np.asarray(X_val))
    if n == 0:
        raise ValueError("the validation set is empty")
    return _random_rows(n, n_max, seed)


def _features(rf: RandomForestClassifier, X_val: ArrayLike, rows: IntArray) -> Features:
    # FastTree nie sprawdza wejścia, a X_val (inaczej niż X_train w oob.py) nie musi
    # pochodzić z danych lasu
    X = to_float32(np.asarray(X_val)[rows])
    if X.ndim != 2 or X.shape[1] != rf.n_features_in_:
        raise ValueError(f"X_val has shape {X.shape}, expected (n, {rf.n_features_in_})")
    return X


def _tree_predictions(rf: RandomForestClassifier, X: Features) -> NDArray[np.int16]:
    """pred[i, n] = indeks klasy drzewa i (kolejność rf.estimators_) dla próbki n. Liczone raz
    na las i cechy (forest_memo): val_votes i val_calibration_set kolejnych metod z calib="val"
    korzystają z tej samej macierzy (tylko do odczytu)."""
    def compute() -> NDArray[np.int16]:
        trees = fast_trees(rf)
        pred = np.empty((len(trees), len(X)), dtype=np.int16)
        for i, tree in enumerate(trees):
            pred[i] = tree.predict(X)
        return pred
    return forest_memo(rf, ("val_predictions", *array_key(X)), compute)


def val_predictions(rf: RandomForestClassifier, X_val: ArrayLike, n_max: int | None = None,
                    seed: int = 0) -> NDArray[np.int16]:
    """pred[i, n] = indeks klasy drzewa i (kolejność rf.estimators_) dla próbki walidacyjnej n
    (co najwyżej n_max losowych wierszy X_val); tylko do odczytu, wspólne z val_votes."""
    rows = val_rows(X_val, n_max, seed)
    return _tree_predictions(rf, _features(rf, X_val, rows))


def val_leaf_ids(rf: RandomForestClassifier, X_val: ArrayLike, n_max: int | None = None,
                 seed: int = 0) -> tuple[NDArray[np.int32], FloatArray]:
    """(ids, table): ids[i, n] to wiersz table z rozkładem klas liścia drzewa i (kolejność
    rf.estimators_) dla próbki walidacyjnej n (co najwyżej n_max losowych wierszy X_val);
    bez -1, bo las nie widział zbioru walidacyjnego. Raz na las i cechy (forest_memo)."""
    X = _features(rf, X_val, val_rows(X_val, n_max, seed))
    every = np.arange(len(X))
    return forest_memo(rf, ("val_leaf_ids", *array_key(X)), lambda: _leaf_ids(
        ((tree, every, X) for tree in fast_trees(rf)), len(X), len(rf.classes_)))


def val_votes(rf: RandomForestClassifier, X_val: ArrayLike, n_max: int | None = None,
              seed: int = 0) -> IntArray:
    """votes[n, i] = ile drzew głosuje na klasę i dla próbki walidacyjnej n (w wierszu
    suma T)."""
    return votes_from_predictions(val_predictions(rf, X_val, n_max, seed), len(rf.classes_))


def val_calibration_set(rf: RandomForestClassifier, X_val: ArrayLike, y_val: ArrayLike,
                        n_max: int | None = None,
                        seed: int = 0) -> tuple[NDArray[Any], IntArray]:
    """(pred, y): pred[i, n] to indeks klasy drzewa i (kolejność rf.estimators_) dla próbki
    walidacyjnej n, y[n] to indeks jej klasy prawdziwej w rf.classes_. Próbki klas, których
    las nie zna (nie było ich w danych uczących), są pomijane."""
    X_val, y_val = np.asarray(X_val), np.asarray(y_val)
    if len(y_val) != len(X_val):
        raise ValueError(f"X_val has {len(X_val)} rows, y_val {len(y_val)}")
    rows = val_rows(X_val, n_max, seed)
    known = np.isin(y_val[rows], rf.classes_)
    # predykcje dla wszystkich wylosowanych wierszy (wspólne z val_votes), potem wybór
    pred = _tree_predictions(rf, _features(rf, X_val, rows))
    if not known.all():
        pred = pred[:, known]
    return pred, np.searchsorted(rf.classes_, y_val[rows[known]])
