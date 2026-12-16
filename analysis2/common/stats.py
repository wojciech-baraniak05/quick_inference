"""Przedziały ufności i testy, wprost na scipy.

W obrębie zbioru jednostką jest przebieg (seed, fold): 25 przebiegów 5 x 5 CV. Zbiory uczące
przebiegów się nakładają, więc wariancję średniej poprawiamy jak Nadeau i Bengio (2003):
Var = (1/J + n_test/n_train) s^2. Między zbiorami jednostką jest zbiór (Demšar 2006)."""
import numpy as np
import pandas as pd
from scipy import stats


def holm(p: pd.Series | np.ndarray) -> np.ndarray:
    """Korekta Holma: p_(i) posortowane rosnąco -> max_{j <= i} min(1, (m - j + 1) p_(j))."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(p)
    out[order] = adjusted
    return out


def nadeau_bengio(values: np.ndarray, ratio: float, alpha: float) -> dict:
    """Średnia J przebiegów, przedział t i dwustronne p (H0: średnia = 0) z błędem
    standardowym sqrt((1/J + ratio) s^2), ratio = n_test / n_train."""
    values = np.asarray(values, dtype=float)
    J, mean = len(values), values.mean()
    se = np.sqrt((1 / J + ratio) * values.var(ddof=1))
    if se == 0:                                     # wszystkie przebiegi równe
        return {"mean": mean, "lo": mean, "hi": mean, "p": 1.0 if mean == 0 else 0.0}
    half = stats.t.ppf(1 - alpha / 2, J - 1) * se
    p = 2 * stats.t.sf(abs(mean) / se, J - 1)
    return {"mean": mean, "lo": mean - half, "hi": mean + half, "p": p}


def bca(values: np.ndarray, alpha: float) -> dict:
    """Średnia z przedziałem bootstrap BCa (10 000 losowań) przyciętym do [0, 1]: dla
    wielkości ograniczonych. Pomija nakładanie się zbiorów uczących, więc jest za wąski."""
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    if np.ptp(values) == 0:
        return {"mean": mean, "lo": mean, "hi": mean}
    ci = stats.bootstrap((values,), np.mean, confidence_level=1 - alpha, method="BCa",
                         n_resamples=10_000, random_state=np.random.default_rng(0))
    lo, hi = ci.confidence_interval
    return {"mean": mean, "lo": max(lo, 0.0), "hi": min(hi, 1.0)}


def t_interval(values: np.ndarray, alpha: float) -> tuple[float, float]:
    """Przedział t-Studenta średniej niezależnych obserwacji (np. zbiorów)."""
    values = np.asarray(values, dtype=float)
    half = stats.t.ppf(1 - alpha / 2, len(values) - 1) * stats.sem(values)
    return values.mean() - half, values.mean() + half


def critical_difference(k: int, N: int, alpha: float) -> float:
    """CD Nemenyiego: q_alpha sqrt(k (k+1) / (6 N)), q_alpha = kwantyl rozstępu
    studentyzowanego (k, df = inf) / sqrt(2)."""
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return q * np.sqrt(k * (k + 1) / (6 * N))


def rank_biserial(d: np.ndarray) -> float:
    """Korelacja rangowo-dwuseryjna dla par: (W+ - W-) / (W+ + W-), sumy rang |d| różnic
    dodatnich i ujemnych, zera pominięte. +1: zawsze a > b."""
    d = np.asarray(d, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    return (ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum()
