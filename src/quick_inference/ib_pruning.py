"""Statystyczny instance-based pruning (Hernández-Lobato, Martínez-Muñoz, Suárez,
IEEE TPAMI 31(2), 2009), razem z generowaniem tablic progów stopu.
Opis: docs/metody/Metoda IB pruning.md, kod: docs/kod/methods/ib_pruning.md."""
import sys
import time
from collections.abc import Iterable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.ensemble import RandomForestClassifier

from .base import (BoolArray, IntArray, Multiclass, Order, SequentialPruning, check_multiclass,
                   pi_tag, stop_top, stop_top_one, top_k)

Votes = tuple[int, ...]         # liczba głosów na każdą klasę
# tablice progów dostarczane z pakietem (T{T}_L{l}_pi{pi}.npz)
TABLE_DIR = Path(__file__).resolve().parent / "tables"


def table_path(T: int, l: int, pi: float, table_dir: Path | None = None) -> Path:
    return (TABLE_DIR if table_dir is None else table_dir) / f"T{T}_L{l}_pi{pi_tag(pi)}.npz"


def table_shape(T: int, l: int) -> tuple[int, ...]:
    """Kształt tablicy progów: k-ty rywal (k = 2..l, rywale malejąco) ma najwyżej T // k głosów,
    bo lider i k - 1 rywali przed nim mają co najmniej tyle samo, a suma nie przekracza T."""
    return tuple(T // k + 1 for k in range(2, l + 1))


def sorted_states(T: int, l: int) -> Iterator[Votes]:
    """Krotki rywali (t_2 >= ... >= t_l), dla których istnieje lider t_1 >= t_2 z sumą <= T,
    czyli 2 t_2 + t_3 + ... + t_l <= T: dokładnie komórki tablicy, które bywają czytane."""
    def tail(prefix: Votes, budget: int) -> Iterator[Votes]:
        if len(prefix) == l - 1:
            yield prefix
            return
        for t in range(min(prefix[-1], budget) + 1):
            yield from tail(prefix + (t,), budget - t)

    for t2 in range(T // 2 + 1):
        yield from tail((t2,), T - 2 * t2)


def fit_table(threshold: ArrayLike, T: int, l: int) -> IntArray:
    """Tablica progów w kształcie table_shape(T, l). Gęsta tablica (T+1,)^(l-1) (stare pliki)
    jest przycinana; poza pudełkiem są tylko komórki, których odczyt nigdy nie sięga."""
    threshold = np.asarray(threshold)
    box = table_shape(T, l)
    if threshold.shape not in (box, (T + 1,) * (l - 1)):
        raise ValueError(f"threshold table of shape {threshold.shape} does not fit T={T}, l={l} "
                         f"(expected {box})")
    return np.ascontiguousarray(threshold[tuple(slice(0, n) for n in box)])


class IBTable(NamedTuple):
    threshold: IntArray         # w kształcie table_shape(T, l)
    pi: float
    T: int
    l: int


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


def generate_table(T: int, l: int, pi: float, out_dir: str | Path | None = None) -> Path:
    """Liczy tablicę progów i zapisuje ją jako T{T}_L{l}_pi{pi*100}.npz w out_dir (domyślnie
    tables/ pakietu, skąd IBPruning(pi=...) czyta tablice)."""
    start = time.perf_counter()
    threshold = np.full(table_shape(T, l), T + 1, dtype=np.min_scalar_type(T + 1))
    for rest in sorted_states(T, l):          # t_2 >= t_3 >= ... >= t_l
        for t1 in range(rest[0], T - sum(rest) + 1):
            if p_same((t1,) + rest, T) >= pi:
                threshold[rest] = t1
                break
    win_probability.cache_clear()             # zwolnienie pamięci po obliczeniach
    elapsed = time.perf_counter() - start

    out = TABLE_DIR if out_dir is None else Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = table_path(T, l, pi, out)
    # klucz "prog" w pliku zostaje dla zgodności z tablicami w repozytorium
    np.savez_compressed(path, prog=threshold, T=T, l=l, pi=pi, time=elapsed)
    print(f"saved {path}: shape {threshold.shape}, {elapsed:.2f} s")
    return path


def stop_ib_one(votes: Iterable[int], threshold: NDArray[np.integer[Any]]) -> bool:
    """Czy przy tych głosach (klasy w dowolnej kolejności) można przerwać głosowanie."""
    t = sorted(map(int, votes), reverse=True)
    return bool(t[0] >= threshold[tuple(t[1:])])


@lru_cache(maxsize=None)
def _load_npz(path: str) -> IBTable:
    d = np.load(path)
    T, l = int(d["T"]), int(d["l"])
    return IBTable(fit_table(d["prog"], T, l), float(d["pi"]), T, l)


def load_table(table: str | Path, hint: str = "") -> IBTable:
    """(threshold, pi, T, l) z pliku .npz, progi w kształcie table_shape(T, l) (także ze starych,
    gęstych plików); ścieżka względna jest liczona od tables/ pakietu."""
    path = TABLE_DIR / table                        # ścieżka bezwzględna zostaje bez zmian
    if not path.exists():
        # w komunikacie tablica pakietu jako tables/<plik>
        shown = (path.relative_to(TABLE_DIR.parent).as_posix()
                 if path.is_relative_to(TABLE_DIR.parent) else path)
        raise FileNotFoundError(f"threshold table not found: {shown}{hint}")
    return _load_npz(str(path))


def stop_ib(votes: IntArray, threshold: IntArray) -> BoolArray:
    t = -np.sort(-votes, axis=1)                    # głosy malejąco w każdym wierszu
    return t[:, 0] >= threshold[tuple(t[:, 1:].T)]


class IBPruning(SequentialPruning):
    """Stop, gdy klasa prowadząca wygra pełne głosowanie z prawdopodobieństwem >= pi.
    multiclass=k ("pair" = 2): tablica dla k klas, czytana dla lidera i k - 1 najsilniejszych
    rywali; pozostałe klasy są pomijane, więc liczba klas lasu nie jest ograniczona."""

    threshold: IntArray
    k: int                      # liczba klas tablicy (l dla multiclass="full")

    def __init__(self, threshold: ArrayLike | None = None, pi: float | None = None,
                 table: str | Path | None = None, name: str | None = None,
                 order: Order = "fixed", seed: int | None = None,
                 multiclass: Multiclass = "full") -> None:
        check_multiclass(type(self).__name__, multiclass)
        self.multiclass = multiclass
        self._table_Tl: tuple[int, int] | None = None   # (T, l) zapisane w pliku tablicy
        if table is not None:
            loaded = load_table(table)
            threshold, pi, self._table_Tl = loaded.threshold, loaded.pi, (loaded.T, loaded.l)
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
        k = top_k(self.multiclass, self.l)
        self.k = l = self.l if k is None else k     # liczba klas, dla której jest tablica
        # przy multiclass=k tablica jest dla min(k, l) klas
        need = "" if k is None else f" (multiclass={self.multiclass!r} needs an l={l} table)"
        if self._threshold is None:                 # tablica dobierana do rozmiaru lasu
            assert self.pi is not None
            hint = "" if l == 2 else " or set a smaller multiclass (e.g. 2)"
            loaded = load_table(
                table_path(self.T, l, self.pi),
                f"; create it with generate_table(T={self.T}, l={l}, pi={self.pi}) "
                f"from methods.ib_pruning{hint}")
            threshold, table_Tl = loaded.threshold, (loaded.T, loaded.l)
        else:
            threshold, table_Tl = self._threshold, self._table_Tl
        # T i l tablicy z pliku: z kształtu pudełka nie da się ich odczytać (T = 100 i 101 dają
        # ten sam kształt), tablica podana wprost jest sprawdzana tylko przez kształt
        if table_Tl is not None and table_Tl != (self.T, l):
            raise ValueError(f"{self.name}: table is for T={table_Tl[0]}, l={table_Tl[1]}, "
                             f"forest has T={self.T}, l={self.l}{need}")
        try:
            # pudełko table_shape(T, k) wystarcza też dla k najsilniejszych z l klas: j-ty
            # z nich ma najwyżej T // j głosów
            self.threshold = fit_table(threshold, self.T, l)
        except ValueError as e:
            raise ValueError(f"{self.name}: {e}{need}") from None
        return self

    def _stop_batch(self, votes: IntArray) -> BoolArray:
        return stop_top(votes, self.threshold, self.k)

    def _stop_one(self, votes: IntArray) -> bool:
        return stop_top_one(votes, self.threshold, self.k)
