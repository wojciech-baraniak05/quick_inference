"""Zbiór metod inferencji dopasowanych do jednego lasu (opis:
docs/kod/benchmarking/forest_methods.md)."""
import time
from collections.abc import Iterable
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.ensemble import RandomForestRegressor

from methods import FullAveraging, FullVoting, InferenceMethod, SklearnRF, SklearnRFReg
from methods.base import FloatArray, Forest, IntArray, Labels, Task, TreeOrder

from .modes import Mode, check_modes

RunResult = tuple[Labels, IntArray, FloatArray]     # (Y_pred, N_used, times), wiersz = metoda


class ForestMethods:
    """Metody inferencji dla jednego wytrenowanego lasu; run() zbiera ich wyniki w macierze."""

    def __init__(self, rf: Forest,
                 methods: Iterable[InferenceMethod] | None = None,
                 X_train: ArrayLike | None = None, y_train: ArrayLike | None = None,
                 X_val: ArrayLike | None = None, y_val: ArrayLike | None = None) -> None:
        self.rf = rf
        # przekazywane do fit() każdej metody; X_val, y_val: zbiór walidacyjny, którego las
        # nie widział (metody z calib="val")
        self.X_train, self.y_train = X_train, y_train
        self.X_val, self.y_val = X_val, y_val
        is_regression = isinstance(rf, RandomForestRegressor)
        self.task: Task = "regression" if is_regression else "classification"
        self.classes: Labels = np.empty(0) if is_regression else rf.classes_  # regresja: bez klas
        self.T = len(rf.estimators_)
        self.l = len(self.classes)
        self.methods: list[InferenceMethod] = []
        # nazwa -> czas fit() w sekundach (kalibracja, tablice); tylko do logu, nie do wyników
        self.fit_times: dict[str, float] = {}
        if methods is None:
            methods = ([SklearnRFReg(), FullAveraging()] if is_regression
                       else [SklearnRF(), FullVoting()])
        for m in methods:
            self.add_method(m)
        self.Y_pred: dict[Mode, Labels] = {}
        self.N_used: dict[Mode, IntArray] = {}
        self.times: dict[Mode, FloatArray] = {}
        self.proba: dict[Mode, NDArray[np.float32]] = {}   # run(proba=True): (metody, n, l)

    @property
    def names(self) -> list[str]:
        return [m.name for m in self.methods]

    def add_method(self, method: InferenceMethod) -> Self:
        if method.name in self.names:
            raise ValueError(f"method name '{method.name}' is already used")
        start = time.perf_counter()
        self.methods.append(method.fit(self.rf, self.X_train, self.y_train,
                                       self.X_val, self.y_val))
        self.fit_times[method.name] = time.perf_counter() - start
        return self

    def index(self, name: str) -> int:
        return self.names.index(name)

    def _run_method(self, method: InferenceMethod, X: NDArray[Any],
                    mode: Mode) -> tuple[Labels, IntArray, NDArray[Any] | None]:
        """(y_pred, n_used, głosy); głosy (predict_votes_*) tylko w klasyfikacji, w regresji None."""
        if self.task == "regression":
            if mode == "batch":
                y, n = method.predict_batch(X)
                return y, n, None
            preds = [method.predict_one(x[None, :]) for x in X]
            y, n = zip(*preds)
            return np.array(y), np.array(n), None
        if mode == "batch":
            return method.predict_votes_batch(X)
        votes_preds = [method.predict_votes_one(x[None, :]) for x in X]
        y, n, votes = zip(*votes_preds)
        return np.array(y), np.array(n), np.stack(votes)

    def run(self, X: NDArray[Any], mode: Mode = "batch", n_repeats: int = 1,
            proba: bool = False) -> RunResult:
        """Predykcje, liczby drzew i mediana czasu z n_repeats pomiarów każdej metody.

        Metody z kolejnością drzew (TreeOrder) przed każdym pomiarem, poza mierzonym czasem,
        wracają do stanu generatora po fit() (reset_rng): każde powtórzenie i każdy scenariusz
        losuje te same permutacje, więc wyniki order="random" nie zależą od n_repeats ani od
        listy scenariuszy, a powtórzenia mierzą tę samą pracę.

        Klasyfikacja: mierzone jest predict_votes_* (predykcje razem z głosami odpytanych
        drzew, ten sam przebieg co predict_*). proba=True: z głosów ostatniego pomiaru, poza
        mierzonym czasem, liczony jest rozkład głosów (self.proba[mode], kształt (metody, n, l))
        - tylko do metryk; są to te same drzewa co zapisane predykcje, także przy losowej
        kolejności (sprawdzane: argmax = y_pred). Nie ma drugiego przebiegu."""
        check_modes([mode])
        with_proba = proba and self.task == "classification"
        Y = np.empty((len(self.methods), len(X)), dtype=self.classes.dtype)  # regresja: float64
        N = np.empty((len(self.methods), len(X)), dtype=int)
        P = np.empty((len(self.methods), len(X), self.l), dtype=np.float32) if with_proba else None
        times = np.empty(len(self.methods))
        for i, method in enumerate(self.methods):
            timings = []
            for _ in range(n_repeats):
                if isinstance(method, TreeOrder):
                    method.reset_rng()
                start = time.perf_counter()
                y, n, votes = self._run_method(method, X, mode)
                timings.append(time.perf_counter() - start)
            Y[i], N[i], times[i] = y, n, np.median(timings)
            if P is not None:
                P[i] = method.proba_from_votes(votes, n)
                if not np.array_equal(self.classes[P[i].argmax(axis=1)], Y[i]):
                    raise RuntimeError(f"{method.name}: vote distribution does not match the "
                                       f"{mode} predictions (argmax of the votes != y_pred)")
        self.Y_pred[mode], self.N_used[mode], self.times[mode] = Y, N, times
        if P is not None:
            self.proba[mode] = P
        else:
            self.proba.pop(mode, None)
        return Y, N, times
