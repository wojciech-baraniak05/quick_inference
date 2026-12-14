"""Metoda własna dla regresji: regresyjny GLEE z rozrzutem wyjść liczonym od wartości startowej
z danych uczących (mediana wariancji wyjść out-of-bag). Opis: docs/metody/Metody regresyjne.md,
kod: docs/kod/methods/own_regression.md."""
import numpy as np

from .base import FitData
from .calib_data import oob_variance_stats
from .calibration import (CALIB_ROWS, CALIB_SEED, CalibMode, Multiplier, calib_paths,
                          calibrated_level, half_widths, spread, stop_error_rate)
from .glee_regression import GleeRegression
from .memo import array_key, forest_memo
from .params import check_at_least, pi_tag
from .regression import normal_multiplier
from .types import FloatArray, Order


def scaled_normal_paths(T: int, variances: FloatArray,
                        seed: int = CALIB_SEED) -> tuple[FloatArray, FloatArray]:
    """(S, D) ścieżek normalnych, każda z wariancją losowaną z variances (jednostki celu)."""
    S, D = calib_paths(T, seed)
    sigma2 = np.random.default_rng(seed).choice(variances, len(S)).astype(np.float32)[:, None]
    return sigma2 * S, D * np.sqrt(sigma2)


def own_level(pi: float, multiplier: Multiplier, S: FloatArray, D: FloatArray, t_oob: float,
              sigmaoob_2: float, delta: float) -> float:
    """pi_adj dla OwnRegression: błąd w chwili stopu uśredniony po ścieżkach (S, D)
    w jednostkach celu, przy rzeczywistych delta, t_oob i sigmaoob_2."""
    s = spread(t_oob * sigmaoob_2 + S, t_oob + np.arange(S.shape[1], dtype=float))
    return calibrated_level(pi, lambda p: float(
        stop_error_rate(half_widths(multiplier(p), s), D, [delta])[0]))


class OwnRegression(GleeRegression):
    """Regresyjny GLEE, w którym rozrzut wyjść drzew nie startuje od zera: przed inferencją
    sigmaoob_2 = mediana wariancji wyjść drzew out-of-bag n_prior próbek uczących, a próbka
    testowa zaczyna tak, jakby miała już t_oob wyjść o tej wariancji:
    sigma_t^2 = (t_oob * sigmaoob_2 + S_t) / (t_oob + t - 1). Mnożnik jak w GLEE (kwantyl
    normalny, poprawka na populację skończoną). t_min domyślnie 15 dla każdego pi.
    t_oob = 0: GleeRegression z tym samym t_min. Kalibracja pi uśrednia błąd po próbkach
    uczących."""

    PREFIX = "OWNREG"
    DEFAULT_T_MIN = 15          # jak min_votes GLEE dla pi <= 0.99, ale stałe dla każdego pi
    variances: FloatArray       # wariancje wyjść out-of-bag (sigmaoob_2, kalibracja "normal")

    def __init__(self, pi: float = 0.99, delta: float | None = None,
                 delta_std: float | None = None, t_oob: float = 5.0,
                 t_min: int | None = None, fpc: bool = True, n_prior: int | None = 20000,
                 name: str | None = None, order: Order = "fixed", seed: int | None = None,
                 calibrate: CalibMode | bool = "oob", n_calib: int | None = CALIB_ROWS) -> None:
        if isinstance(t_oob, bool) or not isinstance(t_oob, (int, float)):
            raise ValueError(f"{type(self).__name__}: t_oob must be a number >= 0, "
                             f"got {t_oob!r}")
        check_at_least(type(self).__name__, "t_oob", t_oob, 0)
        self.t_oob = float(t_oob)
        self.n_prior = n_prior
        super().__init__(pi=pi, delta=delta, delta_std=delta_std, t_min=t_min, fpc=fpc,
                         name=name, order=order, seed=seed, calibrate=calibrate,
                         n_calib=n_calib)

    def _default_t_min(self, pi: float) -> int:
        return self.DEFAULT_T_MIN

    def _default_name(self) -> str:
        return f"OWNREG_toob{self.t_oob:g}_pi{pi_tag(self.pi)}_{self._name_tail()}"

    def _fit(self, data: FitData) -> None:
        # wartość startowa przed super()._fit: ten liczy pi_adj i progi z t_oob, sigmaoob_2
        if self.t_oob > 0:
            X_train = data.train(self.name, "the out-of-bag output variance (t_oob > 0)")
            self.variances, _ = oob_variance_stats(self.rf, X_train, self.n_prior)
            if len(self.variances) == 0:
                raise ValueError(f"{self.name}: no training sample has two out-of-bag trees")
            self.sigmaoob_2 = float(np.median(self.variances))
        super()._fit(data)

    def _calibrated_pi(self) -> float:
        if self.t_oob == 0:                         # bez wartości startowej: jak GleeRegression
            return super()._calibrated_pi()

        def level() -> float:
            if self.calibrate == "normal":
                S, D = scaled_normal_paths(self.T, self.variances)
            else:
                S, D = self._oob_paths(False)
            return own_level(self.pi, lambda p: normal_multiplier(self.T, p, self.t_min,
                                                                  self.fpc),
                             S, D, self.t_oob, self.sigmaoob_2, self.delta)
        # raz na las dla tych samych parametrów i danych (np. wariant _rand dzieli wynik z
        # wariantem o stałej kolejności)
        data = self.variances if self.calibrate == "normal" else self.outputs
        key = ("own_level", self.calibrate, self.pi, self.t_min, self.fpc, self.t_oob,
               self.sigmaoob_2, self.delta, *array_key(data))
        return forest_memo(self.rf, key, level)
