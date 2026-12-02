"""Pomiar metod jednego lasu (opis: docs/kod/benchmark/runner.md).

ForestMethods dopasowuje metody do lasu i mierzy je w jednym scenariuszu; Benchmark zbiera
wyniki scenariuszy na jednym zbiorze testowym i zamienia je na wiersze pliku wyników.
Metryk nie liczy (to robi analysis/)."""
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any, Literal, NamedTuple, Self, cast, get_args

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.ensemble import RandomForestRegressor

from quick_inference import (FullAveraging, FullVoting, InferenceMethod, SklearnRF, SklearnRFReg,
                             method_type)
from quick_inference.base import (FloatArray, Forest, IntArray, Labels, Task, TreeOrder,
                                  params_json)

# batch: cały X_test naraz; online: każda próbka osobno
Mode = Literal["batch", "online"]
SUPPORTED_MODES: tuple[Mode, ...] = get_args(Mode)


def check_modes(modes: Sequence[str]) -> tuple[Mode, ...]:
    unknown = [m for m in modes if m not in SUPPORTED_MODES]
    if unknown:
        raise ValueError(f"unknown modes {unknown}, expected from {SUPPORTED_MODES}")
    if not modes:
        raise ValueError("no modes selected")
    return cast(tuple[Mode, ...], tuple(modes))


class ModeResult(NamedTuple):
    """Wyniki jednego scenariusza; wiersz = metoda."""
    y_pred: Labels                          # (metody, n)
    n_used: IntArray                        # (metody, n)
    times: FloatArray                       # (metody,), mediana z n_repeats pomiarów
    proba: NDArray[np.float32] | None       # (metody, n, l); None w regresji i bez proba


def run_settings(task: Task, T: int, l: int, n_test: int, n_online: int,
                 n_repeats: int) -> dict[str, Any]:
    """Ustawienia przebiegu, które Benchmark dopisuje do metadanych. Osobno, żeby tożsamość
    przebiegu dało się złożyć przed treningiem lasu (--resume, StoredRuns)."""
    return {"task": task, "T": T, "l": l, "n_test": n_test,
            "n_online": min(n_online, n_test), "n_repeats": n_repeats}


class ForestMethods:
    """Metody inferencji dopasowane do jednego wytrenowanego lasu."""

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
        self.classes: Labels = np.empty(0) if is_regression else rf.classes_
        self.T = len(rf.estimators_)
        self.l = len(self.classes)
        self.methods: list[InferenceMethod] = []
        self.fit_times: dict[str, float] = {}       # nazwa -> czas fit() w s, tylko do logu
        if methods is None:
            methods = ([SklearnRFReg(), FullAveraging()] if is_regression
                       else [SklearnRF(), FullVoting()])
        for m in methods:
            self.add_method(m)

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

    def _predict(self, method: InferenceMethod, X: NDArray[Any],
                 mode: Mode) -> tuple[Labels, IntArray, NDArray[Any] | None]:
        """(y_pred, n_used, głosy); głosy tylko w klasyfikacji."""
        if self.task == "regression":
            if mode == "batch":
                return *method.predict_batch(X), None
            y, n = zip(*(method.predict_one(x[None, :]) for x in X))
            return np.array(y), np.array(n), None
        if mode == "batch":
            return method.predict_votes_batch(X)
        y, n, votes = zip(*(method.predict_votes_one(x[None, :]) for x in X))
        return np.array(y), np.array(n), np.stack(votes)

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
        Y = np.empty((n_methods, len(X)), dtype=self.classes.dtype)     # regresja: float64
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


class Benchmark:
    """Metody z ForestMethods w wybranych scenariuszach na jednym zbiorze testowym: surowe
    predykcje, liczby odpytanych drzew i czasy."""

    def __init__(self, models: ForestMethods, X_test: ArrayLike, y_test: ArrayLike,
                 metadata: Mapping[str, Any] | None = None, n_online: int = 500,
                 n_repeats: int = 1, save_proba: bool = True,
                 test_idx: ArrayLike | None = None) -> None:
        self.models = models
        self.X_test: NDArray[Any] = np.asarray(X_test)
        self.y_test: Labels = np.asarray(y_test)
        n_test = len(self.X_test)
        # indeksy próbek testowych w zbiorze (kolumna test_idx); None = bez tej kolumny
        self.test_idx: NDArray[np.int32] | None = None
        if test_idx is not None:
            self.test_idx = np.asarray(test_idx, dtype=np.int32)
            if len(self.test_idx) != n_test:
                raise ValueError(f"test_idx has {len(self.test_idx)} entries, X_test "
                                 f"{n_test} rows")
        self.n_online = min(n_online, n_test)
        self.n_repeats = n_repeats
        self.save_proba = save_proba
        self.metadata: dict[str, Any] = {
            **(metadata or {}),
            **run_settings(models.task, models.T, models.l, n_test, n_online, n_repeats),
            "date": datetime.now().isoformat(timespec="seconds"),
        }
        self.results: dict[Mode, ModeResult] = {}

    def run(self, modes: Sequence[str] = SUPPORTED_MODES) -> Self:
        for mode in check_modes(modes):
            n = len(self.X_test) if mode == "batch" else self.n_online
            self.results[mode] = self.models.run(self.X_test[:n], mode=mode,
                                                 n_repeats=self.n_repeats,
                                                 proba=self.save_proba)
        return self

    def to_frame(self) -> pd.DataFrame:
        """Surowe wyniki w układzie pliku wyników (storage.py): wiersz na (scenariusz, metoda),
        kolumny to metadane przebiegu, mode, method, method_type, params (argumenty
        konstruktora metody jako JSON), pi, delta, time_s i tablice y_true, y_pred, n_used;
        opcjonalnie test_idx (z test_idx) i y_proba, proba_classes (z save_proba)."""
        run = {k: v for k, v in self.metadata.items() if not isinstance(v, (list, dict))}
        rows = []
        for mode, res in self.results.items():
            n = res.y_pred.shape[1]
            for i, method in enumerate(self.models.methods):
                row = {**run, "mode": mode, "method": method.name,
                       "method_type": method_type(method), "params": params_json(method),
                       "pi": method.pi, "delta": method.delta,
                       "time_s": float(res.times[i]), "y_true": self.y_test[:n],
                       "y_pred": res.y_pred[i], "n_used": res.n_used[i]}
                if self.test_idx is not None:
                    row["test_idx"] = self.test_idx[:n]
                if res.proba is not None:
                    row["y_proba"] = res.proba[i].ravel()
                    row["proba_classes"] = self.models.classes
                rows.append(row)
        return pd.DataFrame(rows)
