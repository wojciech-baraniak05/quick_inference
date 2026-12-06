"""GLEE: Gaussian Lazy Ensemble Evaluation, reguła wczesnego stopu z artykułu Basilico,
Munson, Kolda, Dixon, Kegelmeyer, "COMET: A Recipe for Learning and Using Large Ensembles
on Massive Data" (ICDM 2011, arXiv:1103.2068), rozdz. II-C. Opis: docs/metody/Metoda GLEE.md, kod:
docs/kod/methods/glee.md."""
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar, Literal, get_args

import numpy as np
from scipy.special import ndtri
from scipy.stats import binom

from .base import FitData, SequentialPruning, stop_top, stop_top_one
from .memo import readonly
from .params import check_at_least, check_choice, check_pi, pi_tag
from .types import BoolArray, Features, FloatArray, IntArray, Order, Suffix

# przedział dla odsetka głosów lidera: "wald" jak w artykule | "exact" Clopper-Pearson,
# sugestia własna (przy jednomyślnych głosach Wald ma szerokość 0 i decyduje samo min_votes)
Interval = Literal["wald", "exact"]
INTERVALS: tuple[Interval, ...] = get_args(Interval)

# skąd odsetek dla lidera: "hard" głosy drzew jak w artykule | "soft" średnia prawdopodobieństw
# klas z liści drzew, sugestia własna (soft_stop)
Voting = Literal["hard", "soft"]
VOTINGS: tuple[Voting, ...] = get_args(Voting)


def alpha_from_pi(pi: float) -> float:
    """alpha = 1 - pi bez błędu zaokrągleń (1 - 0.99 daje 0.010000000000000009)."""
    return round(1 - pi, 12)


def default_min_votes(alpha: float, interval: Interval = "wald") -> int:
    """Minimalna liczba odpytanych drzew przed stopem. "wald": z artykułu (rozdz. II-C): 15,
    30 i 45 dla alpha = 1e-2, 1e-3 i 1e-4 (dla pośrednich alpha wartość ostrzejsza).
    "exact": 1, bo przedział dokładny sam wymaga dość głosów (jednomyślnie:
    n > log(alpha) / log(1/2))."""
    if interval == "exact":
        return 1
    if alpha >= 1e-2:
        return 15
    return 30 if alpha >= 1e-3 else 45


@lru_cache(maxsize=64)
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
    # cache (lru_cache): ta sama tablica dla wszystkich metod o tych parametrach
    return readonly(threshold.astype(np.min_scalar_type(T + 1)))


@dataclass(frozen=True)
class GleeRule:
    """Reguła stopu GLEE (wspólna dla Glee i Own z glee=True): stop, gdy głosy lidera
    i drugiej klasy (t_1, t_2) spełniają t_1 >= threshold[t_2] i odpytano co najmniej n_min
    drzew (minimum liczone na wszystkich odpytanych drzewach, jak w artykule)."""

    threshold: IntArray         # glee_table z min_votes = 1
    n_min: int                  # min_votes albo default_min_votes

    @classmethod
    def build(cls, T: int, pi: float, min_votes: int | None = None,
              interval: Interval = "wald", fpc: bool = True,
              one_sided: bool = True) -> "GleeRule":
        alpha = alpha_from_pi(pi)
        n_min = min_votes if min_votes is not None else default_min_votes(alpha, interval)
        return cls(glee_table(T, alpha, 1, fpc, one_sided, interval), n_min)

    def stop(self, votes: IntArray) -> BoolArray:
        stop = stop_top(votes, self.threshold, 2)
        if self.n_min > 1:
            stop &= votes.sum(axis=1) >= self.n_min
        return stop

    def stop_one(self, votes: IntArray) -> bool:
        return bool(votes.sum() >= self.n_min) and stop_top_one(votes, self.threshold, 2)


def soft_stop(S1: FloatArray, S2: FloatArray, n: int, T: int, alpha: float,
              min_votes: int, fpc: bool = True, one_sided: bool = True) -> BoolArray:
    """GLEE na soft votingu po n drzewach: S1 (m, l) to sumy prawdopodobieństw klas drzew,
    S2 (m, l, l) sumy iloczynów p p^T. Lider a i druga klasa b według S1; na drzewo
    d = p_a - p_b, stop, gdy dolna granica przedziału Walda dla średniej d > 0, z wariancją
    z próby (dzielnik n, jak p(1-p) w wersji hard) i tą samą poprawką na populację skończoną.
    Dla 2 klas to warunek p_a - z s / sqrt(n) > 0.5 dla średniego prawdopodobieństwa lidera."""
    if n < min_votes:
        return np.zeros(len(S1), dtype=bool)
    rows = np.arange(len(S1))
    top2 = np.argsort(-S1, axis=1, kind="stable")[:, :2]     # remis -> niższy indeks klasy
    a, b = top2[:, 0], top2[:, 1]
    mean = (S1[rows, a] - S1[rows, b]) / n
    var = np.maximum((S2[rows, a, a] + S2[rows, b, b] - 2 * S2[rows, a, b]) / n - mean**2, 0)
    a_level = alpha if one_sided else alpha / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = ndtri(1 - a_level) * np.sqrt(var / n)
        if fpc and n > 0.05 * T:
            delta = delta * np.sqrt(max(T - n, 0) / max(T - 1, 1))
        return mean - delta > 0                                 # nan (alpha = 0) -> False


class Glee(SequentialPruning):
    """Stop, gdy dolna granica przedziału ufności dla odsetka głosów lidera przekroczy 0.5.
    Przedział opisuje losową próbę drzew, więc domyślnie każda próbka odpytuje drzewa w
    kolejności losowej bez zwracania (algorytm 2 artykułu); seed = 0 daje powtarzalne wyniki.
    min_votes liczy wszystkie odpytane drzewa, jak w artykule.
    voting="soft" (sugestia własna): odsetek lidera z prawdopodobieństw klas w liściach drzew
    (soft_stop), predykcja = argmax średnich prawdopodobieństw, czyli przybliżenie rf.predict."""

    SUFFIXES: ClassVar[dict[str, Suffix]] = {
        "interval": {"wald": "", "exact": "_cp"},
        "voting": {"hard": "", "soft": "_soft"},
    }
    pi: float
    rule: GleeRule

    def __init__(self, pi: float = 0.99, min_votes: int | None = None, fpc: bool = True,
                 one_sided: bool = True, name: str | None = None,
                 order: Order = "random", seed: int | None = 0,
                 interval: Interval = "wald", voting: Voting = "hard") -> None:
        owner = type(self).__name__
        check_pi(owner, pi, lower=0.5)
        check_choice(owner, "interval", interval, INTERVALS)
        check_choice(owner, "voting", voting, VOTINGS)
        if voting == "soft" and interval == "exact":
            raise ValueError(f"{owner}: interval='exact' (Clopper-Pearson) needs vote counts, "
                             f"use voting='hard' or interval='wald'")
        if min_votes is not None:
            check_at_least(owner, "min_votes", min_votes, 1)
        self.pi, self.alpha = pi, alpha_from_pi(pi)
        self.min_votes, self.fpc, self.one_sided = min_votes, fpc, one_sided
        self.interval, self.voting = interval, voting
        super().__init__(name, order=order, seed=seed)

    def _default_name(self) -> str:
        return f"GLEE_pi{pi_tag(self.pi)}{self._suffix('interval', 'voting', 'order')}"

    def _fit(self, data: FitData) -> None:
        super()._fit(data)
        self.rule = GleeRule.build(self.T, self.pi, self.min_votes, self.interval, self.fpc,
                                   self.one_sided)

    def _stop_batch(self, votes: IntArray) -> BoolArray:
        return self.rule.stop(votes)

    def _stop_one(self, votes: IntArray) -> bool:
        return self.rule.stop_one(votes)

    # --- voting="soft": "głosy" to sumy prawdopodobieństw klas (n, l), więc predict_batch
    # (argmax) i predict_proba_batch (podział przez n_used) z SequentialPruning działają bez zmian

    def _soft_stop(self, S1: FloatArray, S2: FloatArray, n: int) -> BoolArray:
        return soft_stop(S1, S2, n, self.T, self.alpha, self.rule.n_min, self.fpc,
                         self.one_sided)

    def _votes_batch(self, X: Features) -> tuple[FloatArray, IntArray]:
        if self.voting == "hard":
            return super()._votes_batch(X)
        n = len(X)
        S1 = np.zeros((n, self.l))
        S2 = np.zeros((n, self.l, self.l))
        n_used = np.full(n, self.T)
        perm = self._random_orders(n) if self.order == "random" else None
        active = np.arange(n)                       # próbki jeszcze niezdecydowane
        X_active = X                                # ich cechy (przy kolejności wspólnej)
        for k in range(self.T):
            if perm is None:
                asked = [(active, self.trees[k].predict_proba(X_active))]
            else:
                asked = self._ask_trees(X, active, perm[active, k], proba=True)
            for group, p in asked:
                S1[group] += p
                S2[group] += p[:, :, None] * p[:, None, :]
            stop = self._soft_stop(S1[active], S2[active], k + 1)
            if stop.any():
                n_used[active[stop]] = k + 1
                active = active[~stop]
                if len(active) == 0:
                    break
                if perm is None:
                    X_active = X_active[~stop]
        return S1, n_used

    def _votes_one(self, x: Features) -> tuple[FloatArray, int]:
        if self.voting == "hard":
            return super()._votes_one(x)
        S1 = np.zeros(self.l)
        S2 = np.zeros((self.l, self.l))
        for k, tree in enumerate(self._trees_for_one()):
            p = tree.predict_proba(x)[0]
            S1 += p
            S2 += p[:, None] * p[None, :]
            if self._soft_stop(S1[None], S2[None], k + 1)[0]:
                break
        return S1, k + 1
