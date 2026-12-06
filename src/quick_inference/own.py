"""Metoda własna dla klasyfikacji: HYPER z a priori zmieszanym z rozkładem jednostajnym,
opcjonalnie z regułą GLEE (regresja: own_regression.py). Opis: docs/metody/Metoda własna OWN.md,
kod: docs/kod/methods/own.md."""
from typing import ClassVar

from .base import FitData
from .glee import INTERVALS, Glee, GleeRule, Interval
from .hyper import Hyper, PriorBalance, Rivals, SmoothMode
from .params import check_at_least, check_choice, check_pi, pi_tag
from .types import BoolArray, Calib, FloatArray, IntArray, Multiclass, Order, Suffix


class Own(Hyper):
    """HYPER z a priori lam * P_OOB + (1 - lam) * P_jednostajny (lam = 1: HYPER, lam = 0:
    IB pruning); glee=True: stop, gdy pozwala HYPER albo reguła GLEE (pi_glee, min_votes
    i interval jak w Glee). calib="val": P_OOB zastępuje a priori z głosów na zbiorze
    walidacyjnym. smooth_mode i prior_balance jak w Hyper."""

    SUFFIXES: ClassVar[dict[str, Suffix]] = {"interval": Glee.SUFFIXES["interval"]}
    glee_rule: GleeRule         # glee=True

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
        return self.lam * prior + (1 - self.lam) * self.urn.uniform()

    def _fit(self, data: FitData) -> None:
        super()._fit(data)
        if self.glee:
            self.glee_rule = GleeRule.build(self.T, self.pi_glee, self.min_votes, self.interval)

    def _stop_batch(self, votes: IntArray) -> BoolArray:
        stop = super()._stop_batch(votes)
        if self.glee:
            stop |= self.glee_rule.stop(votes)
        return stop

    def _stop_one(self, votes: IntArray) -> bool:
        return super()._stop_one(votes) or (self.glee and self.glee_rule.stop_one(votes))
