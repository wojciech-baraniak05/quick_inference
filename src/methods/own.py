"""Metoda własna dla klasyfikacji: HYPER z a priori zmieszanym z rozkładem jednostajnym,
opcjonalnie z regułą GLEE (regresja: own_regression.py). Opis: implementacja.md, rozdz. 12."""
import numpy as np

from .base import Calib, FloatArray, IntArray, Multiclass, Order, check_at_least, check_pi, pi_tag
from .glee import alpha_from_pi, glee_table
from .hyper import Hyper, SmoothMode, uniform_prior


def merge_glee(threshold: IntArray, glee_threshold: IntArray, pair: bool) -> IntArray:
    """Tablica reguły "HYPER lub GLEE": w każdej komórce mniejszy z dwóch progów głosów
    lidera. threshold ma format hyper_table albo (pair=True) pair_table."""
    T = threshold.shape[1] - 1
    if pair:
        t2 = np.arange(T + 1)[None, :]
    else:                                           # druga klasa: najwięcej głosów poza liderem
        t2 = np.indices(threshold.shape[1:]).max(axis=0)[None]
    # glee_threshold ma T // 2 + 1 elementów: druga klasa nie ma więcej niż połowy głosów
    n = len(glee_threshold)
    glee = np.where(t2 < n, glee_threshold[np.minimum(t2, n - 1)], T + 1)
    return np.minimum(threshold, glee.astype(threshold.dtype))


class Own(Hyper):
    """HYPER z a priori lam * P_OOB + (1 - lam) * P_jednostajny (lam = 1: HYPER, lam = 0:
    IB pruning); glee=True dodaje alternatywę z regułą GLEE. calib="val": P_OOB zastępuje
    a priori z głosów na zbiorze walidacyjnym. smooth_mode jak w Hyper."""

    def __init__(self, pi: float = 0.99, lam: float = 0.5, glee: bool = False,
                 pi_glee: float | None = None, min_votes: int | None = None,
                 n_prior: int | None = 20000, smooth: int = 5, name: str | None = None,
                 order: Order = "fixed", seed: int | None = None,
                 multiclass: Multiclass = "full", calib: Calib = "oob",
                 smooth_mode: SmoothMode = "mean") -> None:
        owner = type(self).__name__
        if not 0 <= lam <= 1:
            raise ValueError(f"{owner}: lam must be in [0, 1], got {lam}")
        pi_glee = pi if pi_glee is None else pi_glee
        if glee:
            check_pi(owner, pi_glee, lower=0.5, param="pi_glee")
        if min_votes is not None:
            check_at_least(owner, "min_votes", min_votes, 1)
        self.lam, self.glee, self.pi_glee, self.min_votes = lam, glee, pi_glee, min_votes
        super().__init__(pi=pi, n_prior=n_prior, smooth=smooth, name=name, order=order,
                         seed=seed, multiclass=multiclass, calib=calib, smooth_mode=smooth_mode)

    def _default_name(self) -> str:
        return (f"OWN_lam{self.lam:g}_pi{pi_tag(self.pi)}" + ("_glee" if self.glee else "")
                + self._variant_suffix())

    def _adjust_prior(self, prior: FloatArray) -> FloatArray:
        pair = self.multiclass == "pair"
        return self.lam * prior + (1 - self.lam) * uniform_prior(self.T, self.l, pair)

    def _adjust_threshold(self, threshold: IntArray) -> IntArray:
        if not self.glee:
            return threshold
        glee = glee_table(self.T, alpha_from_pi(self.pi_glee), self.min_votes)
        return merge_glee(threshold, glee, self.multiclass == "pair")
