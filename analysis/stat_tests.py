"""Testy statystyczne WF-07: McNemar (metoda vs pełny zespół na każdym zbiorze
klasyfikacyjnym), Wilcoxon dla par metod, Friedman z testem post-hoc Nemenyiego (Demšar
2006) i korekta Holma. Każdy wynik zawiera statystykę testową, p-wartość i decyzję
o odrzuceniu hipotezy zerowej na poziomie alpha."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def holm(p: np.ndarray | pd.Series) -> np.ndarray:
    """Korekta Holma (kontrola FWER) wektora p-wartości; NaN zostają NaN."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    order = np.argsort(q, kind="stable")
    adj = np.minimum(np.maximum.accumulate((len(q) - np.arange(len(q))) * q[order]), 1.0)
    res = np.empty_like(q)
    res[order] = adj
    out[ok] = res
    return out


# --------------------------------------------------------------------------------------
# McNemar
# --------------------------------------------------------------------------------------
def mcnemar(b: int, c: int) -> tuple[float, float]:
    """(statystyka, p) testu McNemara na parach niezgodnych: b - rację ma tylko metoda,
    c - tylko pełny zespół. Statystyka chi^2 z poprawką ciągłości, p-wartość z dokładnego
    dwustronnego testu dwumianowego (poprawna także przy małym b + c)."""
    b, c = int(b), int(c)
    if b + c == 0:
        return 0.0, 1.0
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    return float(chi2), float(stats.binomtest(b, b + c, 0.5).pvalue)


def mcnemar_table(m: pd.DataFrame, ref: str, alpha: float) -> pd.DataFrame:
    """McNemar dla każdej pary metoda - pełny zespół (ref) na każdym zbiorze: b i c
    zsumowane po seedach. p-wartości korygowane Holmem w obrębie metody (rodzina = zbiory).
    m: run_metrics jednego scenariusza (z kolumnami b, c)."""
    d = m[m["method"] != ref].groupby(["method", "ds"], sort=False)[["n", "b", "c"]].sum()
    res = [mcnemar(b, c) for b, c in zip(d["b"], d["c"])]
    d["statistic"] = [r[0] for r in res]
    d["p"] = [r[1] for r in res]
    d["p_holm"] = d.groupby(level="method", sort=False)["p"].transform(
        lambda p: holm(p.to_numpy()))
    d["reject_H0"] = d["p_holm"] < alpha
    d["direction"] = np.where(~d["reject_H0"], "",
                              np.where(d["b"] > d["c"], "method better", "full better"))
    return d.reset_index()


# --------------------------------------------------------------------------------------
# Wilcoxon dla par metod
# --------------------------------------------------------------------------------------
def wilcoxon(d: np.ndarray) -> tuple[float, float]:
    """(statystyka W, p) dwustronnego testu Wilcoxona dla różnic sparowanych d; same zera
    (metody nierozróżnialne) dają (0, 1)."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0 or np.allclose(d, 0):
        return 0.0, 1.0
    r = stats.wilcoxon(d, zero_method="zsplit")
    return float(r.statistic), float(r.pvalue)


def wilcoxon_pairs(piv: pd.DataFrame, alpha: float, higher_better: bool = True,
                   log: bool = False) -> pd.DataFrame:
    """Wilcoxon dla wszystkich par metod (kolumny piv) po zbiorach (wiersze piv; brakujące
    wartości pomijane parami), p-wartości korygowane Holmem po wszystkich parach.
    log=True porównuje logarytmy (dla ilorazów, np. przyspieszenia); effect to wtedy
    mediana ilorazu a / b, inaczej mediana różnicy a - b."""
    rows = []
    for a, b in combinations(piv.columns, 2):
        both = piv[[a, b]].dropna()
        x, y = both[a].to_numpy(dtype=float), both[b].to_numpy(dtype=float)
        d = np.log(x) - np.log(y) if log else x - y
        w, p = wilcoxon(d)
        med = float(np.median(d)) if len(d) else np.nan
        rows.append({"method_a": a, "method_b": b, "n_datasets": len(d),
                     "effect": np.exp(med) if log else med,
                     "effect_type": "median a / b" if log else "median a - b",
                     "statistic": w, "p": p})
    out = pd.DataFrame(rows, columns=["method_a", "method_b", "n_datasets", "effect",
                                      "effect_type", "statistic", "p"])
    out["p_holm"] = holm(out["p"].to_numpy())
    out["reject_H0"] = out["p_holm"] < alpha
    better = (out["effect"] > (1 if log else 0)) == higher_better
    out["better"] = np.where(~out["reject_H0"], "",
                             np.where(better, out["method_a"], out["method_b"]))
    return out


# --------------------------------------------------------------------------------------
# Friedman + Nemenyi
# --------------------------------------------------------------------------------------
def ranks(piv: pd.DataFrame, higher_better: bool = True) -> pd.DataFrame:
    """Rangi metod w każdym zbiorze (1 = najlepsza, remisy: średnia ranga)."""
    return piv.rank(axis=1, ascending=not higher_better, method="average")


def friedman(piv: pd.DataFrame, higher_better: bool = True) -> dict[str, float]:
    """Test Friedmana z poprawką na remisy (jak scipy.stats.friedmanchisquare) dla tabeli
    zbiór x metoda bez braków. Same remisy dają statystykę 0 i p = 1."""
    R = ranks(piv, higher_better).to_numpy(dtype=float)
    N, k = R.shape
    if N < 2 or k < 3:
        raise ValueError(f"friedman: needs >= 2 datasets and >= 3 methods, got {N} x {k}")
    ties = 0.0
    for row in R:
        _, t = np.unique(row, return_counts=True)
        ties += (t ** 3 - t).sum()
    denom = 1 - ties / (N * k * (k * k - 1))
    sums = R.sum(axis=0)
    chi2 = 12 / (N * k * (k + 1)) * (sums ** 2).sum() - 3 * N * (k + 1)
    if denom <= 1e-12:
        return {"statistic": 0.0, "p": 1.0, "N": N, "k": k}
    chi2 /= denom
    return {"statistic": float(chi2), "p": float(stats.chi2.sf(chi2, k - 1)), "N": N, "k": k}


def critical_difference(k: int, n: int, alpha: float) -> float:
    """Krytyczna różnica średnich rang w teście Nemenyiego (Demšar 2006)."""
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6 * n)))


def nemenyi(mean_ranks: pd.Series, n: int, alpha: float) -> pd.DataFrame:
    """Test post-hoc Nemenyiego dla wszystkich par: statystyka q = |R_a - R_b| / SE,
    p-wartość z rozkładu studentyzowanego rozstępu (kontroluje FWER sama, bez Holma)."""
    k = len(mean_ranks)
    se = np.sqrt(k * (k + 1) / (6 * n))
    rows = []
    for a, b in combinations(mean_ranks.index, 2):
        q = abs(mean_ranks[a] - mean_ranks[b]) / se
        p = float(stats.studentized_range.sf(q * np.sqrt(2), k, np.inf)) if q > 0 else 1.0
        rows.append({"method_a": a, "method_b": b, "rank_a": mean_ranks[a],
                     "rank_b": mean_ranks[b], "statistic": q, "p": min(p, 1.0)})
    out = pd.DataFrame(rows, columns=["method_a", "method_b", "rank_a", "rank_b",
                                      "statistic", "p"])
    out["reject_H0"] = out["p"] < alpha
    out["better"] = np.where(~out["reject_H0"], "",
                             np.where(out["rank_a"] < out["rank_b"], out["method_a"],
                                      out["method_b"]))
    return out


def friedman_nemenyi(piv: pd.DataFrame, alpha: float, higher_better: bool = True
                     ) -> tuple[dict[str, float], pd.Series, pd.DataFrame]:
    """(wynik Friedmana z CD i decyzją, średnie rangi, pary Nemenyiego) dla tabeli
    zbiór x metoda; zbiory z brakami są pomijane."""
    piv = piv.dropna()
    res = friedman(piv, higher_better)
    mean_ranks = ranks(piv, higher_better).mean().sort_values()
    res["cd"] = critical_difference(res["k"], res["N"], alpha)
    res["reject_H0"] = res["p"] < alpha
    return res, mean_ranks, nemenyi(mean_ranks, res["N"], alpha)
