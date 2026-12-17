"""Pomiar metod jednego lasu (opis: docs/kod/benchmark/measure.md).

ForestMethods dopasowuje metody do lasu i mierzy je w jednym scenariuszu; measure_forest
mierzy je we wszystkich scenariuszach na jednym zbiorze testowym i zwraca wiersze pliku
wyników bez kolumn przebiegu (te dopisuje run.py). Metryk nie liczy (to robi analysis2/),
plików nie zapisuje (to robi storage.py)."""
import time
from collections.abc import Sequence
from datetime import datetime
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.ensemble import RandomForestRegressor

from quick_inference import InferenceMethod, method_type
from quick_inference.base import TreeOrder, params_json
from quick_inference.types import FloatArray, Forest, IntArray, Labels, Task

from .modes import Mode, check_modes


class ModeResult(NamedTuple):
    """Wyniki jednego scenariusza; wiersz = metoda."""
    y_pred: Labels                          # (metody, n)
    n_used: IntArray                        # (metody, n)
    times: FloatArray                       # (metody,), mediana z n_repeats pomiarów
    proba: NDArray[np.float32] | None       # (metody, n, l); None w regresji i bez proba


class ForestMethods:
    """Metody inferencji dopasowane do jednego wytrenowanego lasu. Metody dochodzą po jednej
    (add_method), żeby błąd fit jednej nie przerywał reszty."""

    def __init__(self, rf: Forest, X_train: ArrayLike, y_train: ArrayLike,
                 X_val: ArrayLike | None, y_val: ArrayLike | None) -> None:
        self.rf = rf
        # przekazywane do fit() każdej metody; X_val, y_val: zbiór walidacyjny, którego las
        # nie widział (metody z calib="val")
        self.X_train, self.y_train = X_train, y_train
        self.X_val, self.y_val = X_val, y_val
        is_regression = isinstance(rf, RandomForestRegressor)
        self.task: Task = "regression" if is_regression else "classification"
        self.classes: Labels = np.empty(0) if is_regression else rf.classes_
        # typ predykcji: liczby w regresji, etykiety lasu w klasyfikacji
        self.y_dtype = np.dtype(float) if is_regression else self.classes.dtype
        self.T = len(rf.estimators_)
        self.l = len(self.classes)
        self.methods: list[InferenceMethod] = []
        self.fit_times: dict[str, float] = {}       # nazwa -> czas fit() w s, tylko do logu

    @property
    def names(self) -> list[str]:
        return [m.name for m in self.methods]

    def add_method(self, method: InferenceMethod) -> None:
        if method.name in self.names:
            raise ValueError(f"method name '{method.name}' is already used")
        start = time.perf_counter()
        self.methods.append(method.fit(self.rf, self.X_train, self.y_train,
                                       self.X_val, self.y_val))
        self.fit_times[method.name] = time.perf_counter() - start

    def _predict(self, method: InferenceMethod, X: NDArray[Any],
                 mode: Mode) -> tuple[Labels, IntArray, NDArray[Any] | None]:
        """(y_pred, n_used, głosy); głosy tylko w klasyfikacji (predict_votes_*), w regresji
        None. Cała praca w środku jest mierzona, więc bez dodatkowych wywołań na próbkę."""
        votes = self.task == "classification"
        if mode == "batch":
            return method.predict_votes_batch(X) if votes else (*method.predict_batch(X), None)
        one = method.predict_votes_one if votes else method.predict_one
        cols = list(zip(*(one(x[None, :]) for x in X)))
        return np.array(cols[0]), np.array(cols[1]), np.stack(cols[2]) if votes else None

    def run(self, X: NDArray[Any], mode: Mode = "batch", n_repeats: int = 1,
            proba: bool = False) -> ModeResult:
        """Predykcje, liczby drzew i mediana czasu z n_repeats pomiarów każdej metody.

        Metody z kolejnością drzew (TreeOrder) przed każdym pomiarem, poza mierzonym czasem,
        wracają do stanu generatora po fit() (reset_rng): wyniki order="random" nie zależą od
        n_repeats ani od listy scenariuszy, a powtórzenia mierzą tę samą pracę.

        Klasyfikacja: mierzone jest predict_votes_* (predykcje razem z głosami odpytanych
        drzew). proba=True: rozkład głosów liczony z ostatniego pomiaru poza mierzonym czasem,
        z tych samych drzew co predykcje (sprawdzane: argmax = y_pred)."""
        check_modes([mode])
        n_methods = len(self.methods)
        Y = np.empty((n_methods, len(X)), dtype=self.y_dtype)
        N = np.empty((n_methods, len(X)), dtype=int)
        times = np.empty(n_methods)
        P = (np.empty((n_methods, len(X), self.l), dtype=np.float32)
             if proba and self.task == "classification" else None)
        for i, method in enumerate(self.methods):
            timings = []
            for _ in range(n_repeats):
                if isinstance(method, TreeOrder):
                    method.reset_rng()
                start = time.perf_counter()
                y, n, votes = self._predict(method, X, mode)
                timings.append(time.perf_counter() - start)
            Y[i], N[i], times[i] = y, n, np.median(timings)
            if P is not None:
                P[i] = method.proba_from_votes(votes, n)
                if not np.array_equal(self.classes[P[i].argmax(axis=1)], Y[i]):
                    raise RuntimeError(f"{method.name}: vote distribution does not match the "
                                       f"{mode} predictions (argmax of the votes != y_pred)")
        return ModeResult(Y, N, times, P)


def measure_forest(fm: ForestMethods, X_test: ArrayLike, y_test: ArrayLike,
                   test_idx: ArrayLike, modes: Sequence[str], n_online: int, n_repeats: int,
                   save_proba: bool) -> pd.DataFrame:
    """Metody fm w scenariuszach modes na jednym zbiorze testowym: wiersz na (scenariusz,
    metoda) w układzie pliku wyników (storage.py) bez kolumn przebiegu, które dopisuje run.py.

    Kolumny: mode, method, method_type, params (argumenty konstruktora metody jako JSON), pi,
    delta, time_s, tablice y_true, y_pred, n_used, test_idx (indeksy próbek testowych w zbiorze)
    i finished_at (koniec pomiaru); y_proba, proba_classes przy save_proba w klasyfikacji.
    Scenariusz online bierze pierwsze n_online próbek. Kolejność kolumn ustala storage."""
    X_test, y_test = np.asarray(X_test), np.asarray(y_test)
    test_idx = np.asarray(test_idx, dtype=np.int32)
    results = {}
    for mode in check_modes(modes):
        n = len(X_test) if mode == "batch" else min(n_online, len(X_test))
        results[mode] = fm.run(X_test[:n], mode=mode, n_repeats=n_repeats, proba=save_proba)
    finished_at = datetime.now().isoformat(timespec="seconds")
    rows = []
    for mode, res in results.items():
        n = res.y_pred.shape[1]
        for i, method in enumerate(fm.methods):
            row = {"mode": mode, "method": method.name,
                   "method_type": method_type(method), "params": params_json(method),
                   "pi": method.pi, "delta": method.delta,
                   "time_s": float(res.times[i]), "y_true": y_test[:n],
                   "y_pred": res.y_pred[i], "n_used": res.n_used[i],
                   "test_idx": test_idx[:n], "finished_at": finished_at}
            if res.proba is not None:
                row["y_proba"] = res.proba[i].ravel()
                row["proba_classes"] = fm.classes
            rows.append(row)
    return pd.DataFrame(rows)
