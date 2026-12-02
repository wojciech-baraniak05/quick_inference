"""Benchmark metod jednego lasu na jednym zbiorze testowym (opis:
docs/kod/benchmarking/benchmark.md)."""
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from methods.base import FloatArray, IntArray, Labels, Task, params_json
from methods.registry import method_type

from .forest_methods import ForestMethods
from .modes import SUPPORTED_MODES, Mode, check_modes


def run_settings(task: Task, T: int, l: int, n_test: int, n_online: int,
                 n_repeats: int) -> dict[str, Any]:
    """Ustawienia przebiegu, które Benchmark dopisuje do metadanych (kolumny przebiegu w pliku
    wyników). Osobno, żeby tożsamość przebiegu dało się złożyć przed treningiem lasu
    (testing.py --resume, StoredRuns)."""
    return {"task": task, "T": T, "l": l, "n_test": n_test,
            "n_online": min(n_online, n_test), "n_repeats": n_repeats}


class Benchmark:
    """Uruchamia metody z ForestMethods w wybranych scenariuszach i zbiera surowe wyniki:
    predykcje, liczby odpytanych drzew i czasy. Metryk nie liczy (to robi analysis/)."""

    def __init__(self, models: ForestMethods, X_test: ArrayLike, y_test: ArrayLike,
                 metadata: Mapping[str, Any] | None = None, n_online: int = 500,
                 n_repeats: int = 1, save_proba: bool = True,
                 test_idx: ArrayLike | None = None) -> None:
        self.models: ForestMethods | None = models
        self.X_test: NDArray[Any] | None = np.asarray(X_test)
        self.y_test: Labels = np.asarray(y_test)
        self.n_test = len(self.X_test)
        # indeksy próbek testowych w zbiorze (kolumna test_idx pliku wyników); None = bez niej
        self.test_idx: NDArray[np.int32] | None = None
        if test_idx is not None:
            self.test_idx = np.asarray(test_idx, dtype=np.int32)
            if len(self.test_idx) != self.n_test:
                raise ValueError(f"test_idx has {len(self.test_idx)} entries, X_test "
                                 f"{self.n_test} rows")
        self.n_online = min(n_online, self.n_test)
        self.n_repeats = n_repeats
        # klasyfikacja: rozkład głosów odpytanych drzew w wynikach (tylko do metryk,
        # liczony poza pomiarem czasu: ForestMethods.run(proba=True), batch i online)
        self.save_proba = save_proba
        self.T, self.classes = models.T, models.classes
        self.task: Task = models.task
        self.names: list[str] = []
        self.pi_levels: dict[str, float] = {}       # nazwa -> pi (tylko metody, które mają pi)
        self.deltas: dict[str, float] = {}          # nazwa -> tolerancja (regresja)
        self.method_types: dict[str, str] = {}      # nazwa -> klucz typu (method_type)
        self.params: dict[str, str] = {}            # nazwa -> parametry jako JSON (params_json)
        self._snapshot_methods(models)
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.metadata.update(
            run_settings(self.task, models.T, models.l, self.n_test, n_online, n_repeats),
            methods=self.names, date=datetime.now().isoformat(timespec="seconds"),
        )
        self.Y_pred: dict[Mode, Labels] = {}
        self.N_used: dict[Mode, IntArray] = {}
        self.times: dict[Mode, FloatArray] = {}
        self.proba: dict[Mode, NDArray[np.float32]] = {}

    def _snapshot_methods(self, models: ForestMethods) -> None:
        self.names = list(models.names)
        self.pi_levels = {m.name: m.pi for m in models.methods if m.pi is not None}
        self.deltas = {m.name: m.delta for m in models.methods if m.delta is not None}
        self.method_types = {m.name: method_type(m) for m in models.methods}
        self.params = {m.name: params_json(m) for m in models.methods}

    def _n(self, mode: Mode) -> int:
        return self.n_test if mode == "batch" else self.n_online

    def run(self, modes: Sequence[str] = SUPPORTED_MODES) -> Self:
        if self.models is None or self.X_test is None:
            raise RuntimeError("Benchmark has no forest or X_test after release(); "
                               "create a new Benchmark")
        self._snapshot_methods(self.models)         # metody mogły dojść po __init__
        self.metadata["methods"] = self.names
        if self.deltas:
            self.metadata["deltas"] = self.deltas
        for mode in check_modes(modes):
            Y, N, t = self.models.run(self.X_test[: self._n(mode)], mode=mode,
                                      n_repeats=self.n_repeats, proba=self.save_proba)
            self.Y_pred[mode], self.N_used[mode], self.times[mode] = Y, N, t
            if mode in self.models.proba:
                self.proba[mode] = self.models.proba[mode]
            else:
                self.proba.pop(mode, None)
        return self

    def release(self) -> Self:
        """Zwalnia las, dane uczące i X_test. Wyniki zostają, run() przestaje działać."""
        self.models = None
        self.X_test = None
        return self

    def to_frame(self) -> pd.DataFrame:
        """Surowe wyniki w układzie pliku wyników (storage.py): wiersz na (scenariusz, metoda),
        kolumny to metadane przebiegu, mode, method, method_type, params (wszystkie argumenty
        konstruktora metody jako JSON), pi, delta, time_s i tablice y_true, y_pred, n_used.
        Gdy podano test_idx, dochodzi tablica test_idx (indeksy próbek w zbiorze, w kolejności
        y_true). Gdy w scenariuszu liczono rozkład głosów (save_proba, klasyfikacja), dochodzą
        y_proba (spłaszczone (n, l), float32) i proba_classes."""
        # listy i słowniki metadanych (methods, deltas) są już wierszami i kolumnami pi, delta
        run = {k: v for k, v in self.metadata.items() if not isinstance(v, (list, dict))}
        rows = []
        for mode, Y in self.Y_pred.items():
            y_true = self.y_test[: Y.shape[1]]
            for i, name in enumerate(self.names):
                row = {**run, "mode": mode, "method": name,
                       "method_type": self.method_types.get(name),
                       "params": self.params.get(name), "pi": self.pi_levels.get(name), "delta": self.deltas.get(name),
                       "time_s": float(self.times[mode][i]), "y_true": y_true,
                       "y_pred": Y[i], "n_used": self.N_used[mode][i]}
                if self.test_idx is not None:
                    row["test_idx"] = self.test_idx[: Y.shape[1]]
                if mode in self.proba:
                    row["y_proba"] = self.proba[mode][i].ravel()
                    row["proba_classes"] = self.classes
                rows.append(row)
        return pd.DataFrame(rows)
