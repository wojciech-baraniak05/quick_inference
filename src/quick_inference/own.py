"""Metoda własna dla klasyfikacji: HYPER z a priori zmieszanym z rozkładem jednostajnym,
opcjonalnie z regułą GLEE (regresja: own_regression.py). Opis: docs/metody/Metoda własna OWN.md,
kod: docs/kod/methods/own.md."""
from typing import Self

from numpy.typing import ArrayLike
from sklearn.ensemble import RandomForestClassifier

from .base import stop_top, stop_top_one
from .glee import INTERVALS, Interval, alpha_from_pi, default_min_votes, glee_table
from .hyper import Hyper, PriorBalance, Rivals, SmoothMode, uniform_prior
from .params import check_at_least, check_choice, check_pi, pi_tag
from .types import BoolArray, Calib, FloatArray, IntArray, Multiclass, Order


class Own(Hyper):
    """HYPER z a priori lam * P_OOB + (1 - lam) * P_jednostajny (lam = 1: HYPER, lam = 0:
    IB pruning); glee=True: stop, gdy pozwala HYPER albo reguła GLEE (pi_glee, min_votes
    i interval jak w Glee). calib="val": P_OOB zastępuje a priori z głosów na zbiorze
    walidacyjnym. smooth_mode i prior_balance jak w Hyper."""

    glee_threshold: IntArray    # tablica glee_table (glee=True)
    glee_n_min: int             # minimum odpytanych drzew dla reguły GLEE

    def __init__(self, pi: float = 0.99, lam: float = 0.5, glee: bool = False,
                 pi_glee: float | None = None, min_votes: int | None = None,
                 n_prior: int | None = 20000, smooth: int = 5, name: str | None = None,
                 order: Order = "fixed", seed: int | None = None,
                 multiclass: Multiclass = "full", calib: Calib = "oob",
                 smooth_mode: SmoothMode = "mean", interval: Interval = "wald",
                 prior_balance: PriorBalance = "none", rivals: Rivals = "anonymous") -> None:
        owner = type(self).__name__
        check_choice(owner, "interval", interval, INTERVALS)
        if not 0 <= lam <= 1:
            raise ValueError(f"{owner}: lam must be in [0, 1], got {lam}")
        pi_glee = pi if pi_glee is None else pi_glee
        if glee:
            check_pi(owner, pi_glee, lower=0.5, param="pi_glee")
        if min_votes is not None:
            check_at_least(owner, "min_votes", min_votes, 1)
        self.lam, self.glee, self.pi_glee, self.min_votes = lam, glee, pi_glee, min_votes
        self.interval = interval
        super().__init__(pi=pi, n_prior=n_prior, smooth=smooth, name=name, order=order,
                         seed=seed, multiclass=multiclass, calib=calib, smooth_mode=smooth_mode,
                         prior_balance=prior_balance, rivals=rivals)

    def _default_name(self) -> str:
        glee = "_glee" + self._suffix("interval") if self.glee else ""
        return f"OWN_lam{self.lam:g}_pi{pi_tag(self.pi)}{glee}{self._variant_suffix()}"

    def _adjust_prior(self, prior: FloatArray) -> FloatArray:
        mode = self._mode
        if mode == "full":
            uniform = uniform_prior(self.T, self.l)
        elif mode == "anonymous":                   # format topk_prior: osobno każda klasa
            uniform = uniform_prior(self.T, self.l, self.k)
        else:                                       # subset_priors: każdy podzbiór k klas
            uniform = uniform_prior(self.T, self.k)
        return self.lam * prior + (1 - self.lam) * uniform

    def fit(self, rf: RandomForestClassifier, X_train: ArrayLike | None = None,
            y_train: ArrayLike | None = None, X_val: ArrayLike | None = None,
            y_val: ArrayLike | None = None) -> Self:
        super().fit(rf, X_train, y_train, X_val, y_val)
        if self.glee:                               # jak Glee.fit: minimum osobno, na wszystkich
            alpha = alpha_from_pi(self.pi_glee)     # odpytanych drzewach
            self.glee_n_min = (self.min_votes if self.min_votes is not None
                               else default_min_votes(alpha, self.interval))
            self.glee_threshold = glee_table(self.T, alpha, 1, interval=self.interval)
        return self

    def _stop_batch(self, votes: IntArray) -> BoolArray:
        stop = super()._stop_batch(votes)
        if self.glee:
            stop |= stop_top(votes, self.glee_threshold, 2) & (votes.sum(axis=1) >= self.glee_n_min)
        return stop

    def _stop_one(self, votes: IntArray) -> bool:
        return super()._stop_one(votes) or (
            self.glee and bool(votes.sum() >= self.glee_n_min)
            and stop_top_one(votes, self.glee_threshold, 2))
