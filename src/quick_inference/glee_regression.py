"""Regresyjny wariant GLEE: przedział normalny dla średniej pełnego lasu (pętla:
regression.py). Opis: docs/metody/Metody regresyjne.md, kod: docs/kod/methods/glee_regression.md."""
from .calibration import CALIB_ROWS, CalibMode
from .glee import alpha_from_pi, default_min_votes
from .regression import SequentialRegression, normal_multiplier
from .types import FloatArray, Order


class GleeRegression(SequentialRegression):
    """Regresyjny GLEE: dwustronny przedział normalny dla średniej pełnego lasu,
    c[t] = z_{(1+pi)/2} * rho[t] / sqrt(t), rho to poprawka na populację skończoną.
    t_min=None: jak min_votes w klasyfikacyjnym GLEE (15, 30 albo 45), bo przybliżenie
    normalne jest słabe dla małych t."""

    PREFIX = "GLEEREG"

    def __init__(self, pi: float = 0.99, delta: float | None = None,
                 delta_std: float | None = None, t_min: int | None = None, fpc: bool = True,
                 name: str | None = None, order: Order = "fixed",
                 seed: int | None = None, calibrate: CalibMode | bool = "oob",
                 n_calib: int | None = CALIB_ROWS) -> None:
        self.fpc = fpc
        super().__init__(pi=pi, delta=delta, delta_std=delta_std, t_min=t_min, name=name,
                         order=order, seed=seed, calibrate=calibrate, n_calib=n_calib)

    def _default_t_min(self, pi: float) -> int:
        return default_min_votes(alpha_from_pi(pi))

    def _multiplier(self, p: float) -> FloatArray:
        return normal_multiplier(self.T, p, self.t_min, self.fpc)

    def _calibrated_pi(self) -> float:
        return self._worst_case_pi("normal", self.fpc)
