"""Wczesny stop w regresji: metody odniesienia, mnożniki c[t], wspólna pętla oraz regresyjne
warianty IB pruning i GLEE. Kalibracja poziomu pi_adj: calibration.py.
Opis: docs/metody/Metody regresyjne.md, kod: docs/kod/methods/regression.md."""
import warnings
from functools import lru_cache
from typing import Any, Self

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtri, stdtrit
from sklearn.ensemble import RandomForestRegressor

from .base import (FastRegTree, Features, FloatArray, InferenceMethod, Order, Prediction, Task,
                   TreeOrder, array_key, check_at_least, check_pi, fast_reg_trees, forest_memo,
                   pi_tag)
from .calibration import (CALIB_ROWS, CalibMode, Multiplier, calib_paths,
                          check_calibrate, oob_paths, scale_grid, worst_case_on_paths)
from .glee import alpha_from_pi, default_min_votes
from .oob import oob_outputs


class RegressionMethod(InferenceMethod):
    """Bazowa klasa metod dla lasu regresyjnego: predykcją jest średnia wyjść drzew."""

    task: Task = "regression"
    rf: RandomForestRegressor
    trees: list[FastRegTree]

    def fit(self, rf: RandomForestRegressor, X_train: ArrayLike | None = None,
            y_train: ArrayLike | None = None, X_val: ArrayLike | None = None,
            y_val: ArrayLike | None = None) -> Self:
        if not isinstance(rf, RandomForestRegressor):
            raise ValueError(f"{self.name}: regression method, "
                             f"but the forest is {type(rf).__name__}")
        self.rf = rf
        self.trees = fast_reg_trees(rf)
        self.classes = np.empty(0)
        self.T = len(self.trees)
        self.l = 0
        self.n_features = rf.n_features_in_
        return self


class FullAveraging(RegressionMethod):
    """Średnia wyjść wszystkich drzew, liczona drzewo po drzewie."""

    name = "full_averaging"

    def predict_batch(self, X: ArrayLike) -> Prediction:
        X = self._X32(X)
        total = np.zeros(len(X))
        for tree in self.trees:
            total += tree.predict(X)
        return total / self.T, np.full(len(X), self.T)

    def predict_one(self, x: ArrayLike) -> tuple[Any, int]:
        x = self._X32(x)
        total = 0.0
        for tree in self.trees:
            total += tree.predict(x)[0]
        return total / self.T, self.T


class SklearnRFReg(FullAveraging):
    """Predykcja lasu regresyjnego ze scikit-learn (rf.predict): średnia wyjść wszystkich drzew,
    czyli to samo co FullAveraging (suma w kolejności rf.estimators_, potem podział przez T).
    Liczona na FastRegTree, a nie przez rf.predict: wynik jest ten sam, ale bez walidacji
    wejścia i joblib, które w scenariuszu online kosztują wielokrotnie więcej niż samo
    uśrednianie (jak SklearnRF w voting.py)."""

    name = "rf_sklearn"


def fpc_correction(T: int) -> FloatArray:
    """rho[t] = sqrt((T - t) / (T - 1)) dla t > 0.05 * T, inaczej 1 (t = 0..T)."""
    t = np.arange(T + 1)
    return np.where(t > 0.05 * T, np.sqrt((T - t) / max(T - 1, 1)), 1.0)


def student_multiplier(T: int, pi: float, t_min: int = 2, nu0: float = 0.0) -> FloatArray:
    """c[t] = q_{nu0 + t - 1, (1 + pi) / 2} * sqrt((T - t) / (T * t)) dla t = 0..T; inf tam,
    gdzie po t zapytaniach nie wolno przerwać (t < t_min albo brak stopni swobody)."""
    t = np.arange(T + 1)
    df = nu0 + t - 1
    c = np.full(T + 1, np.inf)
    ok = (t >= max(t_min, 1)) & (df > 0)
    with np.errstate(invalid="ignore"):             # pi = 1: inf * 0 dla t = T
        c[ok] = stdtrit(df[ok], (1 + pi) / 2) * np.sqrt((T - t[ok]) / (T * t[ok]))
    return c


def normal_multiplier(T: int, pi: float, t_min: int = 2, fpc: bool = True) -> FloatArray:
    """c[t] = z_{(1 + pi) / 2} * rho[t] / sqrt(t) dla t = 0..T; inf dla t < t_min."""
    t = np.arange(T + 1)
    c = np.full(T + 1, np.inf)
    ok = t >= max(t_min, 2)                         # s_t wymaga co najmniej dwóch wyjść
    rho = fpc_correction(T) if fpc else np.ones(T + 1)
    with np.errstate(invalid="ignore"):             # pi = 1: inf * 0 dla t = T
        c[ok] = ndtri((1 + pi) / 2) * rho[ok] / np.sqrt(t[ok])
    return c


def sum_sq_threshold(c: FloatArray, delta: float, nu0: float = 0.0,
                        sigma0_2: float = 0.0) -> FloatArray:
    """Warunek c[t] * sigma_t <= delta zapisany dla sumy kwadratów odchyleń S_t wyjść:
    stop, gdy S_t <= threshold[t], gdzie sigma_t^2 = (nu0 * sigma0_2 + S_t) / (nu0 + t - 1).
    threshold[t] = -1: po t zapytaniach nie wolno przerwać; threshold[T] = inf."""
    T = len(c) - 1
    t = np.arange(T + 1)
    threshold = np.full(T + 1, -1.0)
    ok = np.isfinite(c) & (c > 0)
    threshold[ok] = (delta / c[ok]) ** 2 * (nu0 + t[ok] - 1) - nu0 * sigma0_2
    threshold[c == 0] = np.inf
    threshold[T] = np.inf                           # po wszystkich drzewach zawsze koniec
    return threshold


def _kind_multiplier(kind: str, T: int, t_min: int, fpc: bool) -> Multiplier:
    if kind == "student":
        return lambda p: student_multiplier(T, p, t_min)
    if kind == "normal":
        return lambda p: normal_multiplier(T, p, t_min, fpc)
    raise ValueError(f"unknown multiplier kind {kind!r}")


@lru_cache(maxsize=64)
def worst_case_level(kind: str, T: int, pi: float, t_min: int, fpc: bool = True) -> float:
    """pi_adj dla mnożnika bez a priori ("student": IBRegression, "normal": GleeRegression)
    na ścieżkach N(0, 1): worst_case_on_paths, bez danych (cache)."""
    return worst_case_on_paths(pi, _kind_multiplier(kind, T, t_min, fpc), *calib_paths(T))


class SequentialRegression(TreeOrder, RegressionMethod):
    """Wczesny stop w regresji: drzewa odpowiadają po kolei, a próbka kończy, gdy
    multiplier[t] * rozrzut wyjść <= delta. Podklasa podaje _multiplier(p) i _calibrated_pi().
    calibrate: mnożnik dla poziomu pi_adj >= pi, przy którym błąd w chwili stopu (a nie dla
    ustalonego t) wynosi najwyżej 1 - pi, w symulacji na wyjściach out-of-bag ("oob",
    domyślnie; True) albo normalnych ("normal"); "none" (False): mnożnik wprost dla pi.
    n_calib: ile próbek uczących daje wyjścia out-of-bag do kalibracji "oob"."""

    PREFIX = "REG"
    DEFAULT_T_MIN = 2           # najmniej drzew przed stopem (s_t wymaga dwóch wyjść)
    pi: float
    pi_adj: float               # poziom użyty w mnożniku (= pi bez kalibracji)
    delta: float
    nu0: float = 0.0            # a priori wariancji wyjść: liczba pseudoobserwacji
    sigma0_2: float = 0.0       # i ich wariancja
    multiplier: FloatArray      # c[t], t = 0..T
    threshold_S: FloatArray     # próg sumy kwadratów odchyleń, t = 0..T
    outputs: FloatArray         # wyjścia out-of-bag (oob_outputs) dla calibrate="oob"

    def __init__(self, pi: float = 0.99, delta: float | None = None,
                 delta_std: float | None = None, t_min: int | None = None,
                 name: str | None = None, order: Order = "fixed", seed: int | None = None,
                 calibrate: CalibMode | bool = "oob", n_calib: int | None = CALIB_ROWS) -> None:
        owner = type(self).__name__
        calibrate = check_calibrate(owner, calibrate)
        check_pi(owner, pi)
        if (delta is None) == (delta_std is None):
            raise ValueError(f"{owner}: give exactly one of delta (in target units) "
                             f"and delta_std (in standard deviations of y_train)")
        tolerance = delta if delta is not None else delta_std
        assert tolerance is not None
        if tolerance <= 0:
            raise ValueError(f"{owner}: tolerance must be positive, got {tolerance}")
        if t_min is None:
            t_min = self._default_t_min(pi)
        check_at_least(owner, "t_min", t_min, 1)
        self.pi, self._delta, self.delta_std, self.t_min = pi, delta, delta_std, t_min
        self.calibrate, self.n_calib = calibrate, n_calib
        self._set_order(order, seed)
        super().__init__(name)

    def _default_t_min(self, pi: float) -> int:
        """t_min, gdy konstruktor dostał None."""
        return self.DEFAULT_T_MIN

    def _default_name(self) -> str:
        return f"{self.PREFIX}_pi{pi_tag(self.pi)}_{self._name_tail()}"

    def _name_tail(self) -> str:
        """Koniec domyślnej nazwy: d{delta} albo ds{delta_std} i przyrostki kolejności
        i kalibracji, np. "ds0.05_rand"."""
        tol = f"d{self._delta:g}" if self._delta is not None else f"ds{self.delta_std:g}"
        return tol + self._suffix("order", "calibrate")

    def _multiplier(self, p: float) -> FloatArray:
        """Tablica c[t] dla poziomu p, t = 0..T; inf tam, gdzie po t zapytaniach nie wolno
        przerwać."""
        raise NotImplementedError

    def _calibrated_pi(self) -> float:
        """pi_adj (wywoływane w fit po ustaleniu delta, gdy calibrate != "none")."""
        raise NotImplementedError

    def _worst_case_pi(self, kind: str, fpc: bool = True) -> float:
        """pi_adj dla mnożnika bez a priori: najgorszy przypadek po skali wyjść - na ścieżkach
        normalnych dla każdej skali (cache), albo na wyjściach out-of-bag sprowadzonych do
        odchylenia 1 dla skal występujących w danych (scale_grid)."""
        t_min = max(self.t_min, 2)
        if self.calibrate == "normal":
            return worst_case_level(kind, self.T, self.pi, t_min, fpc)
        # wynik zależy tylko od poniższych parametrów i wyjść out-of-bag: warianty różniące się
        # np. kolejnością drzew (_rand) liczą go raz na las
        key = ("worst_case_pi", kind, self.pi, t_min, fpc, self.delta, *array_key(self.outputs))
        return forest_memo(self.rf, key, lambda: worst_case_on_paths(
            self.pi, _kind_multiplier(kind, self.T, t_min, fpc), *self._oob_paths(True),
            scale_grid(self.outputs, self.delta)))

    def _oob_paths(self, standardize: bool) -> tuple[FloatArray, FloatArray]:
        """oob_paths dla self.outputs, raz na las (ścieżki nie zależą od pi, delta ani metody)."""
        key = ("oob_paths", standardize, self.T, *array_key(self.outputs))
        return forest_memo(self.rf, key, lambda: oob_paths(self.outputs, self.T, standardize))

    def fit(self, rf: RandomForestRegressor, X_train: ArrayLike | None = None,
            y_train: ArrayLike | None = None, X_val: ArrayLike | None = None,
            y_val: ArrayLike | None = None) -> Self:
        super().fit(rf)
        if self.calibrate == "oob":
            if X_train is None:
                raise ValueError(f"{self.name}: calibrate='oob' needs the forest's training data "
                                 f"in fit(rf, X_train) (or use calibrate='normal')")
            self.outputs = oob_outputs(rf, X_train, self.n_calib)
        if self._delta is not None:
            self.delta = self._delta
        else:
            if y_train is None:
                raise ValueError(f"{self.name}: delta_std needs y_train "
                                 f"in fit(rf, X_train, y_train)")
            assert self.delta_std is not None
            self.delta = self.delta_std * float(np.std(np.asarray(y_train, dtype=float)))
            if self.delta <= 0:
                raise ValueError(f"{self.name}: y_train has zero standard deviation, "
                                 f"use delta instead of delta_std")
        self._init_order()
        self.pi_adj = self.pi if self.calibrate == "none" else self._calibrated_pi()
        if self.pi_adj >= 1 > self.pi:
            warnings.warn(f"{self.name}: calibration gives pi_adj = 1, so the method never "
                          f"stops before T = {self.T} trees (increase t_min or delta)",
                          RuntimeWarning, stacklevel=2)
        self.multiplier = self._multiplier(self.pi_adj)
        self.threshold_S = sum_sq_threshold(self.multiplier, self.delta, self.nu0, self.sigma0_2)
        self._threshold_list: list[float] = self.threshold_S.tolist()
        return self

    def predict_batch(self, X: ArrayLike) -> Prediction:
        X = self._X32(X)
        if self.order == "random":
            return self._predict_batch_random(X)
        y_pred = np.empty(len(X))
        n_used = np.full(len(X), self.T)
        active = np.arange(len(X))                  # próbki jeszcze niezdecydowane
        X_active = X                                # ich cechy, średnie i sumy kwadratów
        mean = np.zeros(len(X))
        S = np.zeros(len(X))
        for k, tree in enumerate(self.trees):
            y = tree.predict(X_active)
            d = y - mean
            mean += d / (k + 1)
            S += d * (y - mean)
            stop = S <= self.threshold_S[k + 1]
            if stop.any():
                y_pred[active[stop]] = mean[stop]
                n_used[active[stop]] = k + 1
                active = active[~stop]
                if len(active) == 0:
                    break
                X_active, mean, S = X_active[~stop], mean[~stop], S[~stop]
        return y_pred, n_used

    def _predict_batch_random(self, X: Features) -> Prediction:
        n = len(X)
        n_used = np.full(n, self.T)
        mean = np.zeros(n)
        S = np.zeros(n)
        y = np.empty(n)
        perm = self._random_orders(n)
        active = np.arange(n)
        for k in range(self.T):
            for group, pred in self._ask_trees(X, active, perm[active, k]):
                y[group] = pred
            d = y[active] - mean[active]
            mean[active] += d / (k + 1)
            S[active] += d * (y[active] - mean[active])
            stop = S[active] <= self.threshold_S[k + 1]
            n_used[active[stop]] = k + 1
            active = active[~stop]
            if len(active) == 0:
                break
        return mean, n_used

    def predict_one(self, x: ArrayLike) -> tuple[Any, int]:
        x = self._X32(x)
        threshold = self._threshold_list
        mean, S, t = 0.0, 0.0, 0
        for tree in self._trees_for_one():
            t += 1
            y = float(tree.predict(x)[0])
            d = y - mean
            mean += d / t
            S += d * (y - mean)
            if S <= threshold[t]:
                break
        return mean, t


class IBRegression(SequentialRegression):
    """Regresyjny IB pruning: przedział predykcyjny t-Studenta dla średniej pełnego lasu,
    c[t] = t_{t-1, (1+pi)/2} * sqrt((T - t) / (T * t)). t_min = 10, bo identyczne wyjścia
    głębokich drzew (S_t = 0) zatrzymywałyby próbkę po 2 drzewach
    (docs/kod/methods/regression.md)."""

    PREFIX = "IBREG"
    DEFAULT_T_MIN = 10

    def _multiplier(self, p: float) -> FloatArray:
        return student_multiplier(self.T, p, max(self.t_min, 2))

    def _calibrated_pi(self) -> float:
        return self._worst_case_pi("student")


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
