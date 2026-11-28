"""GLEE: Gaussian Lazy Ensemble Evaluation, reguła wczesnego stopu z artykułu Basilico,
Munson, Kolda, Dixon, Kegelmeyer, "COMET: A Recipe for Learning and Using Large Ensembles
on Massive Data" (ICDM 2011, arXiv:1103.2068), rozdz. II-C. Opis: implementacja.md, rozdz. 6."""
from typing import Literal, Self, get_args

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtri
from scipy.stats import binom
from sklearn.ensemble import RandomForestClassifier

from .base import (ORDER_SUFFIX, BoolArray, IntArray, Order, SequentialPruning, check_at_least,
                   check_choice, check_pi, pi_tag, stop_pair, stop_pair_one)

# przedział dla odsetka głosów lidera: "wald" - normalny z artykułu | "exact" - dokładny
# (Clopper-Pearson), SUGESTIA WŁASNA: przy jednomyślnych głosach przedział Walda ma szerokość 0,
# więc o stopie decyduje samo min_votes; przedział dokładny daje minimum z poziomu ufności
Interval = Literal["wald", "exact"]
INTERVALS: tuple[Interval, ...] = get_args(Interval)
INTERVAL_SUFFIX: dict[Interval, str] = {"wald": "", "exact": "_cp"}


def alpha_from_pi(pi: float) -> float:
    """alpha = 1 - pi bez błędu zaokrągleń (1 - 0.99 daje 0.010000000000000009)."""
    return round(1 - pi, 12)


def default_min_votes(alpha: float, interval: Interval = "wald") -> int:
    """Minimalna liczba odpytanych drzew przed stopem. "wald": wartość z artykułu (rozdz. II-C,
    dobrana tam symulacją): 15, 30 i 45 dla alpha = 1e-2, 1e-3 i 1e-4 (dla pośrednich alpha
    wartość ostrzejsza). "exact": 1, bo przedział dokładny sam nie pozwala przerwać przy małej
    liczbie głosów (głosy jednomyślne: stop od n > log(alpha) / log(1/2), np. 6 dla 0.02)."""
    if interval == "exact":
        return 1
    if alpha >= 1e-2:
        return 15
    return 30 if alpha >= 1e-3 else 45


def glee_table(T: int, alpha: float, min_votes: int | None = None, fpc: bool = True,
               one_sided: bool = True, interval: Interval = "wald") -> IntArray:
    """threshold[t_2] = najmniejsze t_1, przy którym wolno przerwać (T + 1: nie da się);
    t_1 >= t_2 to głosy klasy prowadzącej i drugiej w kolejności. min_votes dotyczy tu
    n = t_1 + t_2 (Own z glee=True); Glee liczy tablicę z min_votes = 1 i minimum sprawdza
    osobno, na wszystkich odpytanych drzewach, jak w artykule.
    interval="exact": stop, gdy dolna granica jednostronnego przedziału Cloppera-Pearsona
    > 0.5, czyli P(Bin(n, 1/2) >= t_1) < alpha; bez poprawki na populację skończoną."""
    if min_votes is None:
        min_votes = default_min_votes(alpha, interval)
    a = alpha if one_sided else alpha / 2
    t2 = np.arange(T // 2 + 1)[:, None]
    t1 = np.arange(T + 1)[None, :]
    n = t1 + t2
    with np.errstate(divide="ignore", invalid="ignore"):
        if interval == "exact":
            bound_ok = (t1 > 0) & (binom.sf(t1 - 1, n, 0.5) < a)
        else:
            p = t1 / n
            delta = ndtri(1 - a) * np.sqrt(p * (1 - p) / n)
            if fpc:
                rho = np.sqrt(np.clip(T - n, 0, None) / max(T - 1, 1))
                delta = delta * np.where(n > 0.05 * T, rho, 1.0)
            bound_ok = p - delta > 0.5                          # nan (alpha = 0) -> False
        stop = (n >= min_votes) & (n <= T) & bound_ok
    threshold = np.where(stop.any(axis=1), stop.argmax(axis=1), T + 1)
    return threshold.astype(np.min_scalar_type(T + 1))


class Glee(SequentialPruning):
    """Stop, gdy dolna granica przedziału ufności dla odsetka głosów lidera przekroczy 0.5.
    Przedział opisuje losową próbę drzew, więc domyślnie każda próbka odpytuje drzewa w
    kolejności losowej bez zwracania (algorytm 2 artykułu); seed = 0 daje powtarzalne wyniki.
    min_votes liczy wszystkie odpytane drzewa, jak w artykule (przy wielu klasach także głosy
    klas spoza pary lider - druga klasa). interval="exact": przedział dokładny zamiast Walda
    (sugestia własna, przyrostek _cp)."""

    pi: float
    threshold: IntArray
    n_min: int                  # minimum odpytanych drzew (min_votes albo default_min_votes)

    def __init__(self, pi: float = 0.99, min_votes: int | None = None, fpc: bool = True,
                 one_sided: bool = True, name: str | None = None,
                 order: Order = "random", seed: int | None = 0,
                 interval: Interval = "wald") -> None:
        owner = type(self).__name__
        check_pi(owner, pi, lower=0.5)
        check_choice(owner, "interval", interval, INTERVALS)
        if min_votes is not None:
            check_at_least(owner, "min_votes", min_votes, 1)
        self.pi, self.alpha = pi, alpha_from_pi(pi)
        self.min_votes, self.fpc, self.one_sided = min_votes, fpc, one_sided
        self.interval = interval
        super().__init__(name, order=order, seed=seed)

    def _default_name(self) -> str:
        return (f"GLEE_pi{pi_tag(self.pi)}{INTERVAL_SUFFIX[self.interval]}"
                f"{ORDER_SUFFIX[self.order]}")

    def fit(self, rf: RandomForestClassifier, X_train: ArrayLike | None = None,
            y_train: ArrayLike | None = None, X_val: ArrayLike | None = None,
            y_val: ArrayLike | None = None) -> Self:
        super().fit(rf)
        self.n_min = (self.min_votes if self.min_votes is not None
                      else default_min_votes(self.alpha, self.interval))
        self.threshold = glee_table(self.T, self.alpha, 1, self.fpc, self.one_sided,
                                    self.interval)
        return self

    def _stop_batch(self, votes: IntArray) -> BoolArray:
        stop = stop_pair(votes, self.threshold)
        if self.n_min > 1:
            stop &= votes.sum(axis=1) >= self.n_min
        return stop

    def _stop_one(self, votes: IntArray) -> bool:
        return bool(votes.sum() >= self.n_min) and stop_pair_one(votes, self.threshold)
