"""Kalibracja poziomu pi_adj regresyjnych metod wczesnego stopu (regression.py,
own_regression.py): symulacja ścieżek wyjść drzew i błędu w chwili stopu.
Opis: implementacja.md, rozdz. 11.4."""
from collections.abc import Callable
from typing import Literal, get_args

import numpy as np
from numpy.typing import ArrayLike

from .base import FloatArray

# Warunek c[t] * sigma_t <= delta jest sprawdzany po każdym drzewie, a próbka staje przy
# pierwszym t, w którym sigma_t jest przypadkiem małe. Przedział z poziomem pi dla ustalonego
# t daje więc w chwili stopu błąd większy niż 1 - pi (T = 501, t_min = 2: ok. 4% zamiast 2%).
# Mnożnik liczony jest dlatego dla poziomu pi_adj >= pi dobranego symulacją tak, żeby
# P(|y_stop - y_T| > delta) <= 1 - pi. Ścieżki wyjść drzew w symulacji:
#   "oob"    - losowane ze zwracaniem z wyjść out-of-bag jednej próbki uczącej (dla próbki
#              testowej każde drzewo jest out-of-bag), więc z prawdziwą skośnością, grubymi
#              ogonami i powtórzeniami wyjść,
#   "normal" - N(0, 1), bez danych,
#   "none"   - bez kalibracji: pi_adj = pi.
CalibMode = Literal["oob", "normal", "none"]
CALIB_MODES: tuple[CalibMode, ...] = get_args(CalibMode)
CALIBRATE_SUFFIX: dict[CalibMode, str] = {"oob": "", "normal": "_ncal", "none": "_nocal"}
CALIB_CELLS = 5_000_000         # ścieżki * T: limit pamięci symulacji (float32)
CALIB_MAX_PATHS = 10_000
CALIB_SEED = 0
CALIB_GRID = np.geomspace(1e-3, 1e2, 121)   # delta / sigma dla najgorszego przypadku
CALIB_STEPS = 20                # kroki bisekcji w skali log(1 - p)
CALIB_P_MAX = 1 - 1e-12
CALIB_ROWS = 5000               # próbki uczące, z których wyjść out-of-bag losowane są ścieżki
CALIB_MIN_OOB = 10              # najmniej drzew out-of-bag próbki użytej w kalibracji
CALIB_SCALE_Q = 0.005           # "oob": najgorszy przypadek po delta / sigma z kwantyli tego rzędu

Multiplier = Callable[[float], FloatArray]  # poziom p -> c[t], t = 0..T


def n_paths(T: int) -> int:
    """Liczba symulowanych ścieżek dla lasu T drzew."""
    return max(1000, min(CALIB_MAX_PATHS, CALIB_CELLS // T))


def path_stats(Z: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Ścieżki wyjść Z (n, T) -> (S, D) tego samego kształtu, gdzie dla t = 1..T S[:, t-1]
    to suma kwadratów odchyleń pierwszych t wyjść, a D[:, t-1] = |średnia_t - średnia_T|."""
    Z = np.asarray(Z, dtype=float)
    T = Z.shape[1]
    t = np.arange(1, T + 1)
    total = np.cumsum(Z, axis=1)
    S = np.maximum(np.cumsum(Z * Z, axis=1) - total ** 2 / t, 0.0)
    D = np.abs(total / t - total[:, -1:] / T)
    return S.astype(np.float32), D.astype(np.float32)


def calib_paths(T: int, seed: int = CALIB_SEED) -> tuple[FloatArray, FloatArray]:
    """(S, D) z path_stats dla wyjść T drzew ~ N(0, 1)."""
    return path_stats(np.random.default_rng(seed).standard_normal((n_paths(T), T)))


def oob_paths(outputs: FloatArray, T: int, standardize: bool,
              seed: int = CALIB_SEED) -> tuple[FloatArray, FloatArray]:
    """(S, D) z path_stats dla ścieżek T wyjść losowanych z wyjść out-of-bag (outputs
    z oob_outputs: wiersz na próbkę, NaN dla drzew, które ją widziały). Każda ścieżka to jedna
    losowa próbka z m >= CALIB_MIN_OOB wyjściami i T wyjść losowanych ze zwracaniem z jej m
    wyjść (bootstrap). Dzięki temu początek ścieżki i jej reszta są niezależne przy danym
    rozkładzie empirycznym, tak jak drzewa odpytane i nieodpytane dla próbki testowej.
    Wcześniejszy wariant (najpierw m wyjść bez powtórzeń, potem T - m ze zwracaniem z tych
    samych m) ściągał średnią T wyjść do średniej początku ścieżki i zaniżał błąd w chwili
    stopu 2-3 razy. standardize=True: wyjścia próbki sprowadzone do średniej 0 i odchylenia 1
    (próbki o stałych wyjściach pominięte), False: w jednostkach celu."""
    vals = np.sort(outputs, axis=1)                 # NaN na końcu wiersza
    count = (~np.isnan(vals)).sum(axis=1)
    keep = count >= CALIB_MIN_OOB
    if standardize:
        with np.errstate(invalid="ignore"):
            std = np.nanstd(vals, axis=1, ddof=1)
        keep &= std > 0
    if not keep.any():
        raise ValueError(f"no training sample has {CALIB_MIN_OOB} out-of-bag trees"
                         + (" with different outputs" if standardize else ""))
    vals, count = vals[keep], count[keep]
    if standardize:
        vals = (vals - np.nanmean(vals, axis=1, keepdims=True)) / std[keep, None]
    rng = np.random.default_rng(seed)
    rows = rng.integers(len(vals), size=n_paths(T))
    m = count[rows, None]
    # powtórzenia wyjść zdarzają się też w lesie (głębokie drzewa często kończą w liściu
    # z tą samą próbką uczącą), a zerowy rozrzut przed t_min nie zatrzymuje próbki
    idx = (rng.random((len(rows), T)) * m).astype(np.intp)
    return path_stats(vals[rows[:, None], idx])


def stop_error_rate(R: FloatArray, D: FloatArray, deltas: ArrayLike) -> FloatArray:
    """Dla każdego delta: odsetek ścieżek, których predykcja w chwili stopu różni się od
    średniej wszystkich T wyjść o więcej niż delta. R[:, t-1] = c[t] * sigma_t (stop po t
    drzewach, gdy R <= delta; po T zawsze), D[:, t-1] = |średnia_t - średnia_T|."""
    M = np.minimum.accumulate(R, axis=1)            # stop po t drzewach <=> M[t-1] <= delta
    M[:, -1] = 0
    # ścieżka staje po t drzewach dla delta z [M_t, M_{t-1}), a myli się, gdy delta < D_t:
    # błąd dla delta z przedziału [M_t, min(M_{t-1}, D_t)) - przedziały ścieżki są rozłączne
    hi = D.copy()
    np.minimum(hi[:, 1:], M[:, :-1], out=hi[:, 1:])
    ok = M < hi
    lo, hi = np.sort(M[ok]), np.sort(hi[ok])
    deltas = np.asarray(deltas, dtype=float)
    counts = np.searchsorted(lo, deltas, "right") - np.searchsorted(hi, deltas, "right")
    return counts / len(R)


def calibrated_level(pi: float, error_at: Callable[[float], float]) -> float:
    """Najmniejszy (z dokładnością bisekcji) poziom p >= pi, przy którym error_at(p) <= 1 - pi;
    1.0 (nigdy nie przerywaj), gdy nie wystarcza nawet p bliskie 1."""
    target = 1 - pi
    if pi >= 1 or error_at(pi) <= target:
        return pi
    if error_at(CALIB_P_MAX) > target:
        return 1.0
    lo, hi = np.log(1 - pi), np.log(1 - CALIB_P_MAX)    # a = log(1 - p), lo: za mało
    for _ in range(CALIB_STEPS):
        mid = (lo + hi) / 2
        if error_at(1 - np.exp(mid)) > target:
            lo = mid
        else:
            hi = mid
    return float(1 - np.exp(hi))


def spread(S: FloatArray, dof: FloatArray) -> FloatArray:
    """sigma_t z sum kwadratów S (n, T) i stopni swobody dof (T,); inf, gdy dof <= 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.sqrt(S / dof)
    s[:, dof <= 0] = np.inf
    return s


def half_widths(c: FloatArray, s: FloatArray) -> FloatArray:
    """R = c[t] * s_t dla t = 1..T, czyli połowa szerokości przedziału po t drzewach (stop,
    gdy R <= delta); inf tam, gdzie po t drzewach nie wolno przerwać."""
    c = c[1:].astype(np.float32)
    with np.errstate(invalid="ignore"):
        R = c * s
    R[:, ~np.isfinite(c)] = np.inf
    return np.nan_to_num(R, nan=0.0, posinf=np.inf)     # c = 0, s = inf: po T drzewach


def scale_grid(outputs: FloatArray, delta: float) -> FloatArray:
    """Siatka delta / sigma dla najgorszego przypadku w trybie "oob": wartości CALIB_GRID
    między kwantylami CALIB_SCALE_Q i 1 - CALIB_SCALE_Q stosunku delta / odchylenie wyjść
    out-of-bag próbek (z co najmniej CALIB_MIN_OOB drzewami), razem z tymi kwantylami."""
    count = (~np.isnan(outputs)).sum(axis=1)
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(outputs[count >= CALIB_MIN_OOB], axis=1, ddof=1).astype(float)
    sd = sd[sd > 0]
    if len(sd) == 0:
        raise ValueError(f"no training sample has {CALIB_MIN_OOB} out-of-bag trees "
                         f"with different outputs")
    lo, hi = np.quantile(delta / sd, [CALIB_SCALE_Q, 1 - CALIB_SCALE_Q])
    return np.unique(np.r_[lo, CALIB_GRID[(CALIB_GRID > lo) & (CALIB_GRID < hi)], hi])


def worst_case_on_paths(pi: float, multiplier: Multiplier, S: FloatArray, D: FloatArray,
                        grid: FloatArray = CALIB_GRID) -> float:
    """pi_adj dla mnożnika bez a priori na ścieżkach o odchyleniu 1 (S, D): reguła zależy
    tylko od delta / sigma, więc błąd liczony jest dla każdego delta / sigma z grid i brany
    najgorszy - gwarancja dla próbki o dowolnej skali wyjść z grid, uśredniona po kształtach
    ścieżek."""
    s = spread(S, np.arange(S.shape[1], dtype=float))     # dof = t - 1
    return calibrated_level(pi, lambda p: float(
        stop_error_rate(half_widths(multiplier(p), s), D, grid).max()))


def check_calibrate(cls_name: str, calibrate: "CalibMode | bool") -> CalibMode:
    """calibrate jako CalibMode; True = "oob" (domyślne), False = "none"."""
    if calibrate is True:
        return "oob"
    if calibrate is False:
        return "none"
    if calibrate not in CALIB_MODES:
        raise ValueError(f"{cls_name}: calibrate must be one of {CALIB_MODES} "
                         f"(or true / false), got {calibrate!r}")
    return calibrate


