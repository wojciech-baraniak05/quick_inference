"""Statystyczny instance-based pruning (Hernández-Lobato, Martínez-Muñoz, Suárez,
IEEE TPAMI 31(2), 2009), razem z generowaniem tablic progów stopu.
Opis: docs/metody/Metoda IB pruning.md, kod: docs/kod/methods/ib_pruning.md."""
import sys
import time
from collections.abc import Iterable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.ensemble import RandomForestClassifier

from data_paths import ROOT, TABLE_DIR

from .base import (MULTICLASS, BoolArray, IntArray, Multiclass,
                   Order, SequentialPruning, check_choice, pi_tag, stop_pair, stop_pair_one)

Votes = tuple[int, ...]         # liczba głosów na każdą klasę


def table_path(T: int, l: int, pi: float) -> Path:
    return TABLE_DIR / f"T{T}_L{l}_pi{pi_tag(pi)}.npz"


def table_shape(T: int, l: int) -> tuple[int, ...]:
    """Kształt tablicy progów: indeks to głosy t_2 >= ... >= t_l klas poza liderem, a przy
    t_1 >= t_2 >= ... i sumie <= T zawsze i * t_i <= T, więc t_i <= T // i."""
    return tuple(T // i + 1 for i in range(2, l + 1))


def sorted_rests(T: int, l: int) -> Iterator[tuple[int, ...]]:
    """Malejące krotki (t_2, ..., t_l), dla których istnieje stan z liderem t_1 >= t_2
    i sumą <= T, czyli 2 * t_2 + t_3 + ... + t_l <= T (tylko komórki tablicy osiągalne)."""
    def extend(prefix: tuple[int, ...], upper: int, budget: int) -> Iterator[tuple[int, ...]]:
        if len(prefix) == l - 1:
            yield prefix
            return
        for t in range(min(upper, budget) + 1):
            yield from extend(prefix + (t,), t, budget - t)
    # budżet dla t_2 liczy też lidera (t_1 >= t_2), dalej tylko kolejne klasy
    for t2 in range(T // 2 + 1):
        yield from extend((t2,), t2, T - 2 * t2)


@lru_cache(maxsize=None)
def win_probability(t: Votes, T: int) -> float:
    """P(klasa 0 ściśle wygra po T głosach | dotychczasowe głosy t) w modelu urny Polyi.
    Rywale (t[1:]) są zawsze posortowani malejąco: przy jednostajnym a priori wynik nie zależy
    od ich kolejności, więc permutacje tego samego stanu dzielą jeden wpis w cache."""
    if sum(t) == T:
        return float(t[0] > max(t[1:]))

    denominator = sum(t) + len(t)
    result = 0.0
    for i in range(len(t)):
        next_votes = t[:i] + (t[i] + 1,) + t[i + 1:]
        next_votes = (next_votes[0],) + tuple(sorted(next_votes[1:], reverse=True))
        result += (t[i] + 1) / denominator * win_probability(next_votes, T)
    return result


def p_same(t: Iterable[int], T: int) -> float:
    """P(klasa prowadząca w t wygra też po wszystkich T głosach), wzór (8) z artykułu."""
    # głębokość rekurencji to ok. T, domyślny limit nie wystarcza dla dużych lasów
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 3 * T + 100))
    # klasa prowadząca na pozycji 0, rywale malejąco (taki stan zakłada win_probability)
    return win_probability(tuple(sorted(map(int, t), reverse=True)), T)


def generate_table(T: int, l: int, pi: float) -> Path:
    """Liczy tablicę progów i zapisuje ją do data/tablice/T{T}_L{l}_pi{pi*100}.npz."""
    start = time.perf_counter()
    threshold = np.full(table_shape(T, l), T + 1, dtype=np.min_scalar_type(T + 1))
    for rest in sorted_rests(T, l):           # t_2 >= t_3 >= ... >= t_l
        for t1 in range(rest[0], T - sum(rest) + 1):
            if p_same((t1,) + rest, T) >= pi:
                threshold[rest] = t1
                break
    win_probability.cache_clear()             # zwolnienie pamięci po obliczeniach
    elapsed = time.perf_counter() - start

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = table_path(T, l, pi)
    # klucz "prog" w pliku zostaje dla zgodności z tablicami w repozytorium
    np.savez_compressed(path, prog=threshold, T=T, l=l, pi=pi, time=elapsed)
    print(f"saved tablice/{path.name}: shape {threshold.shape}, {elapsed:.2f} s")
    return path


def stop_ib_one(votes: Iterable[int], threshold: NDArray[np.integer[Any]]) -> bool:
    """Czy przy tych głosach (klasy w dowolnej kolejności) można przerwać głosowanie."""
    t = sorted(map(int, votes), reverse=True)
    return bool(t[0] >= threshold[tuple(t[1:])])


@lru_cache(maxsize=None)
def _load_npz(path: str) -> tuple[IntArray, float, int, int]:
    d = np.load(path)
    return d["prog"], float(d["pi"]), int(d["T"]), int(d["l"])


def _table_file(table: str | Path, hint: str = "") -> str:
    path = TABLE_DIR / table                        # ścieżka bezwzględna zostaje bez zmian
    if not path.exists():
        # w komunikacie ścieżka względem repozytorium
        shown = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path
        raise FileNotFoundError(f"threshold table not found: {shown}{hint}")
    return str(path)


def load_table(table: str | Path, hint: str = "") -> tuple[IntArray, float]:
    """(threshold, pi) z pliku .npz; ścieżka względna jest liczona od data/tablice/."""
    threshold, pi, _, _ = _load_npz(_table_file(table, hint))
    return threshold, pi


def table_info(table: str | Path) -> tuple[int, int]:
    """(T, l), dla których policzono tablicę z pliku .npz."""
    _, _, T, l = _load_npz(_table_file(table))
    return T, l


def stop_ib(votes: IntArray, threshold: IntArray) -> BoolArray:
    t = -np.sort(-votes, axis=1)                    # głosy malejąco w każdym wierszu
    return t[:, 0] >= threshold[tuple(t[:, 1:].T)]


class IBPruning(SequentialPruning):
    """Stop, gdy klasa prowadząca wygra pełne głosowanie z prawdopodobieństwem >= pi.
    multiclass="pair": przy wielu klasach tablica binarna dla lidera i drugiej klasy."""

    threshold: IntArray

    def __init__(self, threshold: ArrayLike | None = None, pi: float | None = None,
                 table: str | Path | None = None, name: str | None = None,
                 order: Order = "fixed", seed: int | None = None,
                 multiclass: Multiclass = "full") -> None:
        check_choice(type(self).__name__, "multiclass", multiclass, MULTICLASS)
        self.multiclass = multiclass
        self._table_for: tuple[int, int] | None = None     # (T, l) tablicy z pliku
        if table is not None:
            threshold, pi = load_table(table)
            self._table_for = table_info(table)
        if threshold is None and pi is None:
            raise ValueError(f"{type(self).__name__}: give pi, table or threshold")
        self._threshold = None if threshold is None else np.asarray(threshold)
        self.pi = pi
        super().__init__(name, order=order, seed=seed)

    def _default_name(self) -> str:
        base = f"IB_pi{pi_tag(self.pi)}" if self.pi is not None else "ib_pruning"
        return base + self._suffix("multiclass", "order")

    def fit(self, rf: RandomForestClassifier, X_train: ArrayLike | None = None,
            y_train: ArrayLike | None = None, X_val: ArrayLike | None = None,
            y_val: ArrayLike | None = None) -> Self:
        super().fit(rf)
        pair = self.multiclass == "pair"
        l = 2 if pair else self.l                   # liczba klas, dla której jest tablica
        regenerate = f"generate_table(T={self.T}, l={l}, pi={self.pi}) from methods.ib_pruning"
        table_for = self._table_for
        if self._threshold is not None:
            self.threshold = self._threshold
        else:                                       # tablica dobierana do rozmiaru lasu
            assert self.pi is not None
            hint = "" if l == 2 else ' or set multiclass = "pair" (binary table)'
            path = table_path(self.T, l, self.pi)
            self.threshold = load_table(path, f"; create it with {regenerate}{hint}")[0]
            table_for = table_info(path)
        pair_hint = ' (multiclass="pair" needs an l=2 table)' if pair else ""
        if table_for is not None and table_for != (self.T, l):
            raise ValueError(f"{self.name}: table is for T={table_for[0]}, l={table_for[1]}, "
                             f"forest has T={self.T}, l={self.l}{pair_hint}")
        expected = table_shape(self.T, l)
        if self.threshold.shape != expected:
            old = self.threshold.shape == (self.T + 1,) * (l - 1)
            raise ValueError(f"{self.name}: threshold table has shape {self.threshold.shape}, "
                             f"forest with T={self.T}, l={l} needs {expected}{pair_hint}"
                             + (f"; the table is in the old format (T+1)^(l-1), "
                                f"recompute it with {regenerate}" if old else ""))
        return self

    def _stop_batch(self, votes: IntArray) -> BoolArray:
        if self.multiclass == "pair":
            return stop_pair(votes, self.threshold)
        return stop_ib(votes, self.threshold)

    def _stop_one(self, votes: IntArray) -> bool:
        if self.multiclass == "pair":
            return stop_pair_one(votes, self.threshold)
        return stop_ib_one(votes, self.threshold)
