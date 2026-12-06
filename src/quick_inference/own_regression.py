"""Metoda własna dla regresji: IB pruning z informatywnym a priori wariancji wyjść drzew
(empiryczny Bayes na wariancjach wyjść out-of-bag). Opis: docs/metody/Metody regresyjne.md, kod:
docs/kod/methods/own_regression.md."""
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike
from scipy import optimize, stats
from sklearn.ensemble import RandomForestRegressor

from .calibration import (CALIB_ROWS, CALIB_SEED, CalibMode, Multiplier, calib_paths,
                          calibrated_level, half_widths, spread, stop_error_rate)
from .memo import array_key, forest_memo
from .oob import oob_variance_stats
from .params import pi_tag
from .regression import SequentialRegression, student_multiplier
from .types import FloatArray, Order

NU0_MAX = 1000.0                # górna granica nu0 z danych (wariancje prawie równe)
Nu0 = float | Literal["auto"]


def fit_variance_prior(variances: FloatArray, dof: FloatArray) -> tuple[float, float]:
    """Empiryczny Bayes dla a priori wariancji (jak limma): s_i^2 / sigma0_2 ~ F(dof_i, nu0),
    czyli sigma_i^2 ma skalowany odwrotny rozkład chi^2 z nu0 stopniami swobody i skalą
    sigma0_2. Zwraca (nu0, sigma0_2) z największej wiarygodności; nu0 <= NU0_MAX. Zerowe
    wariancje (wszystkie drzewa out-of-bag zgodne) są pomijane."""
    ok = variances > 0
    s2, k = np.asarray(variances, dtype=float)[ok], np.asarray(dof, dtype=float)[ok]
    if len(s2) < 2:
        raise ValueError("variance prior: fewer than two positive out-of-bag variances")

    def nll(p: FloatArray) -> float:
        nu0, s0 = np.exp(p)
        return float(-(stats.f.logpdf(s2 / s0, k, nu0) - np.log(s0)).sum())

    x0 = np.log([5.0, float(np.median(s2))])
    res = optimize.minimize(nll, x0, method="Nelder-Mead",
                            options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 2000})
    nu0, sigma0_2 = np.exp(res.x)
    return float(min(nu0, NU0_MAX)), float(sigma0_2)


def scaled_normal_paths(T: int, variances: FloatArray,
                        seed: int = CALIB_SEED) -> tuple[FloatArray, FloatArray]:
    """(S, D) ścieżek normalnych, każda z wariancją losowaną z variances (jednostki celu)."""
    S, D = calib_paths(T, seed)
    sigma2 = np.random.default_rng(seed).choice(variances, len(S)).astype(np.float32)[:, None]
    return sigma2 * S, D * np.sqrt(sigma2)


def own_level(pi: float, multiplier: Multiplier, S: FloatArray, D: FloatArray, nu0: float,
              sigma0_2: float, delta: float) -> float:
    """pi_adj dla OwnRegression: błąd w chwili stopu uśredniony po ścieżkach (S, D)
    w jednostkach celu, przy rzeczywistych delta, nu0 i sigma0_2."""
    s = spread(nu0 * sigma0_2 + S, nu0 + np.arange(S.shape[1], dtype=float))
    return calibrated_level(pi, lambda p: float(
        stop_error_rate(half_widths(multiplier(p), s), D, [delta])[0]))


class OwnRegression(SequentialRegression):
    """Regresyjny IB pruning z a priori wariancji wyjść: nu0 pseudoobserwacji o wariancji
    sigma0_2. nu0="auto": nu0 i sigma0_2 z empirycznego Bayesa na wariancjach wyjść
    out-of-bag (fit_variance_prior); liczba: sigma0_2 = mediana tych wariancji (nu0 = 0:
    reguła wycofanego IBRegression, archive.py). Kalibracja pi uśrednia błąd po próbkach
    uczących."""

    variances: FloatArray       # wariancje wyjść out-of-bag (a priori, kalibracja "normal")
    dof: FloatArray             # ich stopnie swobody (liczba drzew out-of-bag - 1)

    def __init__(self, pi: float = 0.99, delta: float | None = None,
                 delta_std: float | None = None, nu0: Nu0 = "auto", t_min: int | None = None,
                 n_prior: int | None = 20000, name: str | None = None,
                 order: Order = "fixed", seed: int | None = None,
                 calibrate: CalibMode | bool = "oob", n_calib: int | None = CALIB_ROWS) -> None:
        if nu0 != "auto" and not (isinstance(nu0, (int, float)) and nu0 >= 0):
            raise ValueError(f"{type(self).__name__}: nu0 must be 'auto' or >= 0, got {nu0!r}")
        self.nu0_spec = nu0
        self.nu0 = 0.0 if nu0 == "auto" else float(nu0)    # nu0 = "auto": ustalane w fit
        self.n_prior = n_prior
        super().__init__(pi=pi, delta=delta, delta_std=delta_std, t_min=t_min, name=name,
                         order=order, seed=seed, calibrate=calibrate, n_calib=n_calib)

    def _default_name(self) -> str:
        tag = "EB" if self.nu0_spec == "auto" else f"{self.nu0_spec:g}"
        return f"OWNREG_nu{tag}_pi{pi_tag(self.pi)}_{self._name_tail()}"

    def fit(self, rf: RandomForestRegressor, X_train: ArrayLike | None = None,
            y_train: ArrayLike | None = None, X_val: ArrayLike | None = None,
            y_val: ArrayLike | None = None) -> Self:
        if self.nu0_spec != 0 and isinstance(rf, RandomForestRegressor):  # inny las odrzuci super().fit
            if X_train is None:
                raise ValueError(f"{self.name}: fit(rf, X_train) needs the forest's training data "
                                 f"(out-of-bag output variance)")
            self.variances, self.dof = oob_variance_stats(rf, X_train, self.n_prior)
            if len(self.variances) == 0:
                raise ValueError(f"{self.name}: no training sample has two out-of-bag trees")
            if self.nu0_spec == "auto":
                self.nu0, self.sigma0_2 = fit_variance_prior(self.variances, self.dof)
            else:
                self.sigma0_2 = float(np.median(self.variances))
        return super().fit(rf, X_train, y_train)

    def _multiplier(self, p: float) -> FloatArray:
        return student_multiplier(self.T, p, self.t_min, self.nu0)

    def _calibrated_pi(self) -> float:
        if self.nu0 == 0:                           # bez a priori: najgorszy przypadek po skali
            return self._worst_case_pi("student")

        def level() -> float:
            if self.calibrate == "normal":
                S, D = scaled_normal_paths(self.T, self.variances)
            else:
                S, D = self._oob_paths(False)
            return own_level(self.pi,
                             lambda p: student_multiplier(self.T, p, self.t_min, self.nu0),
                             S, D, self.nu0, self.sigma0_2, self.delta)
        # raz na las dla tych samych parametrów i danych (np. wariant _rand dzieli wynik z
        # wariantem o stałej kolejności)
        data = self.variances if self.calibrate == "normal" else self.outputs
        key = ("own_level", self.calibrate, self.pi, self.t_min, self.nu0, self.sigma0_2,
               self.delta, *array_key(data))
        return forest_memo(self.rf, key, level)
