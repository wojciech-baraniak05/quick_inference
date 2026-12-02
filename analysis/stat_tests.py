"""Testy statystyczne WF-07. Każdy wynik zawiera statystykę testową, p-wartość i decyzję
o odrzuceniu hipotezy zerowej na poziomie alpha.

W obrębie zbioru (jednostka: próbka testowa, liczona raz na przejście; przejście = wszystkie
foldy jednego seeda, przy podziale train/test jeden przebieg):
- McNemar: metoda vs pełny zespół;
- dokładny test dwumianowy gwarancji agree >= pi;
- TOST (równoważność w ±eps) z poprawką Nadeau-Bengio na nakładanie się zbiorów uczących.

Między zbiorami (jednostka: zbiór, wartość = mediana po przebiegach; Demšar 2006):
- Wilcoxon metoda vs kontrola (test główny, Holm po k - 1) i dla wszystkich par (dodatkowo);
- Friedman (chi^2 i F Imana-Davenporta) z testami post-hoc: rangi vs kontrola (Holm) i Nemenyi
  dla wszystkich par; post-hoc odrzuca H0 tylko wtedy, gdy Friedman ją odrzucił."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

# przebieg w tabeli metryk: seed i fold (fold = 0 przy podziale train/test)
RUN_KEY = ["seed", "fold"]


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


def _run_key(m: pd.DataFrame) -> list[str]:
    return [c for c in RUN_KEY if c in m]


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
    """McNemar dla każdej pary metoda - pełny zespół (ref) na każdym zbiorze i w każdym
    przejściu (seed): b i c zsumowane po foldach, więc każda próbka liczy się raz. Sumowanie
    po seedach liczyłoby te same próbki kilka razy i zaniżało p. p-wartości korygowane Holmem
    w obrębie (metoda, seed) (rodzina = zbiory). m: run_metrics jednego scenariusza."""
    d = (m[m["method"] != ref].groupby(["method", "ds", "seed"], sort=False)[["n", "b", "c"]]
         .sum())
    res = [mcnemar(b, c) for b, c in zip(d["b"], d["c"])]
    d["statistic"] = [r[0] for r in res]
    d["p"] = [r[1] for r in res]
    d["p_holm"] = d.groupby(level=["method", "seed"], sort=False)["p"].transform(
        lambda p: holm(p.to_numpy()))
    d["reject_H0"] = d["p_holm"] < alpha
    d["direction"] = np.where(~d["reject_H0"], "",
                              np.where(d["b"] > d["c"], "method better", "full better"))
    return d.reset_index()


def mcnemar_summary(mc: pd.DataFrame) -> pd.DataFrame:
    """Per metoda: zbiory, liczba powtórzeń (seedów) i zbiory, na których H0 odrzucono we
    wszystkich powtórzeniach (reject_all) oraz te z nich, na których za każdym razem lepszy
    był pełny zespół (full_better_all)."""
    g = mc.groupby(["method", "ds"], sort=False)
    per_ds = pd.DataFrame({
        "reject_all": g["reject_H0"].all(),
        "full_better_all": g["direction"].agg(lambda s: bool((s == "full better").all())),
    }).reset_index()
    out = per_ds.groupby("method", sort=False).agg(
        datasets=("ds", "size"), reject_all=("reject_all", "sum"),
        full_better_all=("full_better_all", "sum"))
    out.insert(1, "repetitions", mc.groupby("method", sort=False)["seed"].nunique())
    return out


# --------------------------------------------------------------------------------------
# gwarancja agree >= pi
# --------------------------------------------------------------------------------------
def pi_guarantee_table(m: pd.DataFrame, alpha: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dokładny jednostronny test dwumianowy gwarancji metod z pi: H0: P(zgodność) >= pi,
    H1: < pi, osobno dla każdego przejścia (zbiór, seed; liczby zsumowane po foldach).
    Zgodność: klasyfikacja - ta sama klasa co pełny las (n_agree), regresja - różnica od
    pełnego lasu w tolerancji delta metody (n_agree_delta). Holm w obrębie metody.

    Zwraca (przejścia, metody). W tabeli metod: raw_below - przejścia z zgodnością < pi
    w próbce, violations - istotne po korekcie, agree - zgodność łączna, ci_lo / ci_hi -
    przedział Cloppera-Pearsona (1 - alpha) łącznie po zbiorach w każdym powtórzeniu (każda
    próbka raz): najniższa dolna i najwyższa górna granica po powtórzeniach."""
    k = m["n_agree"] if "n_agree" in m else pd.Series(np.nan, index=m.index)
    if "n_agree_delta" in m and "group" in m:
        k = k.where(m["group"] != "regression", m["n_agree_delta"])
    m = m.assign(k=k)
    m = m[m["pi"].notna() & m["k"].notna()]
    cols = ["method", "pi", "ds", "seed", "n", "k", "agree", "p", "p_holm", "violation"]
    if m.empty:
        return pd.DataFrame(columns=cols), pd.DataFrame()
    g = m.groupby(["method", "ds", "seed"], sort=False)
    d = g[["n", "k"]].sum().astype(int)
    d["pi"] = g["pi"].first()
    d["agree"] = d["k"] / d["n"]
    d["p"] = [stats.binomtest(k, n, pi, alternative="less").pvalue
              for k, n, pi in zip(d["k"], d["n"], d["pi"])]
    d["p_holm"] = d.groupby(level="method", sort=False)["p"].transform(
        lambda p: holm(p.to_numpy()))
    d["violation"] = d["p_holm"] < alpha
    d = d.reset_index()[cols]
    rows = []
    for name, x in d.groupby("method", sort=False):
        cis = []
        for _, rep in x.groupby("seed"):
            ci = stats.binomtest(int(rep["k"].sum()), int(rep["n"].sum()), x["pi"].iloc[0]) \
                .proportion_ci(confidence_level=1 - alpha, method="exact")
            cis.append((ci.low, ci.high))
        rows.append({"method": name, "pi": x["pi"].iloc[0], "passes": len(x),
                     "raw_below": int((x["agree"] < x["pi"]).sum()),
                     "violations": int(x["violation"].sum()),
                     "min_p_holm": float(x["p_holm"].min()),
                     "agree": x["k"].sum() / x["n"].sum(),
                     "ci_lo": min(lo for lo, _ in cis), "ci_hi": max(hi for _, hi in cis)})
    return d, pd.DataFrame(rows).set_index("method")


# --------------------------------------------------------------------------------------
# TOST: równoważność z pełnym zespołem
# --------------------------------------------------------------------------------------
def tost(d: np.ndarray, eps: float, alpha: float = 0.05,
         test_train_ratio: float | None = None) -> dict[str, float | str]:
    """Test równoważności TOST dla różnic sparowanych d (średnia w ±eps) + dwustronny t-test
    różnicy. Werdykt: equivalent (TOST p < alpha), better / worse (istotna różnica, bez
    równoważności), inconclusive (żaden test nie rozstrzyga).

    test_train_ratio = n_test / n_train: różnice z przebiegów, których zbiory uczące się
    nakładają (podziały losowe, foldy walidacji krzyżowej), nie są niezależne, więc wariancja
    średniej to s^2 * (1/J + n_test/n_train) zamiast s^2 / J (poprawka Nadeau-Bengio 2003,
    df = J - 1). None: różnice niezależne (np. z różnych zbiorów)."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    n, mean = len(d), float(d.mean()) if len(d) else np.nan
    if n < 2:
        return {"n": n, "mean": mean, "ci_lo": np.nan, "ci_hi": np.nan, "p_tost": np.nan,
                "p_diff": np.nan, "verdict": "n<2"}
    se = float(np.sqrt(d.var(ddof=1) * (1 / n + (test_train_ratio or 0.0))))
    if se == 0:                                     # wszystkie różnice równe
        p_tost = 0.0 if abs(mean) < eps else 1.0
        p_diff = 1.0 if mean == 0 else 0.0
        lo = hi = mean
    else:
        df = n - 1
        p_tost = max(stats.t.sf((mean + eps) / se, df), stats.t.cdf((mean - eps) / se, df))
        p_diff = 2 * stats.t.sf(abs(mean) / se, df)
        h = stats.t.ppf(1 - alpha, df) * se         # CI 1 - 2 alpha: dualny do TOST
        lo, hi = mean - h, mean + h
    if p_tost < alpha:
        verdict = "equivalent"
    elif p_diff < alpha:
        verdict = "better" if mean > 0 else "worse"
    else:
        verdict = "inconclusive"
    return {"n": n, "mean": mean, "ci_lo": lo, "ci_hi": hi, "p_tost": float(p_tost),
            "p_diff": float(p_diff), "verdict": verdict}


def tost_table(m: pd.DataFrame, ref: str, metric: str, eps: float, alpha: float
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """TOST różnicy metric(metoda) - metric(ref) w ±eps.

    Per zbiór: pary = przebiegi (seed, fold), z poprawką Nadeau-Bengio (n_test / n_train
    z test_size). Łącznie: pary = zbiory (średnia różnica w zbiorze), bez poprawki.
    Zwraca (per zbiór, łącznie z kolumną datasets_equiv)."""
    key = _run_key(m)
    piv = m.pivot_table(index=["ds", *key], columns="method", values=metric, aggfunc="first")
    if ref not in piv:
        return pd.DataFrame(), pd.DataFrame()
    diff = piv.drop(columns=ref).sub(piv[ref], axis=0)
    share = m.groupby("ds")["test_size"].first() if "test_size" in m else pd.Series(dtype=float)
    per_ds = []
    for ds, x in diff.groupby(level="ds", sort=False):
        t = share.get(ds, np.nan)
        ratio = t / (1 - t) if pd.notna(t) and 0 < t < 1 else None
        for name in x.columns:
            per_ds.append({"method": name, "ds": ds, "metric": metric,
                           **tost(x[name].to_numpy(), eps, alpha, ratio)})
    per_ds = pd.DataFrame(per_ds)
    means = diff.groupby(level="ds", sort=False).mean()
    overall = []
    for name in means.columns:
        r = tost(means[name].to_numpy(), eps, alpha)
        n_eq = int(((per_ds["method"] == name) & (per_ds["verdict"] == "equivalent")).sum())
        overall.append({"method": name, "metric": metric, **r, "datasets_equiv": n_eq})
    return per_ds, pd.DataFrame(overall)


# --------------------------------------------------------------------------------------
# Wilcoxon: metoda vs kontrola i wszystkie pary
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


def min_wilcoxon_p(n: int) -> float:
    """Najmniejsza możliwa dwustronna p-wartość dokładnego testu Wilcoxona przy n parach
    (wszystkie różnice tego samego znaku): 2 / 2^n."""
    return 2.0 / 2.0 ** n if n > 0 else 1.0


def power_note(n: int, comparisons: int, alpha: float) -> str | None:
    """Ostrzeżenie, gdy przy n zbiorach Wilcoxon z Holmem po comparisons porównaniach nie
    może odrzucić H0 nawet przy zgodnym znaku różnic na wszystkich zbiorach."""
    if comparisons < 1:
        return None
    need = alpha / comparisons
    if min_wilcoxon_p(n) < need:
        return None
    n_min = int(np.ceil(np.log2(2 / need)))
    return (f"Wilcoxon cannot reject H0 here: with N = {n} datasets the smallest possible "
            f"p is 2/2^{n} = {min_wilcoxon_p(n):.4f}, Holm over {comparisons} comparisons "
            f"needs < {need:.4f} (at least {n_min} datasets)")


def _effect(d: np.ndarray, log: bool) -> float:
    if not len(d):
        return np.nan
    med = float(np.median(d))
    return float(np.exp(med)) if log else med


def wilcoxon_vs_control(piv: pd.DataFrame, control: str, alpha: float,
                        higher_better: bool = True, log: bool = False) -> pd.DataFrame:
    """Test główny: Wilcoxon każdej metody (kolumny piv) z kontrolą po zbiorach (wiersze;
    brakujące wartości pomijane parami), Holm po k - 1 porównaniach. log=True porównuje
    logarytmy (ilorazy, np. przyspieszenie): effect = mediana ilorazu metoda / kontrola,
    inaczej mediana różnicy metoda - kontrola. better: metoda albo kontrola, gdy H0 odrzucona."""
    rows = []
    for name in [c for c in piv.columns if c != control]:
        both = piv[[name, control]].dropna()
        x, y = both[name].to_numpy(dtype=float), both[control].to_numpy(dtype=float)
        d = np.log(x) - np.log(y) if log else x - y
        w, p = wilcoxon(d)
        rows.append({"method": name, "control": control, "n_datasets": len(d),
                     "effect": _effect(d, log),
                     "effect_type": "median method / control" if log
                     else "median method - control", "statistic": w, "p": p})
    out = pd.DataFrame(rows, columns=["method", "control", "n_datasets", "effect",
                                      "effect_type", "statistic", "p"])
    out["p_holm"] = holm(out["p"].to_numpy())
    out["reject_H0"] = out["p_holm"] < alpha
    better = (out["effect"] > (1 if log else 0)) == higher_better
    out["better"] = np.where(~out["reject_H0"], "", np.where(better, out["method"], control))
    return out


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
        rows.append({"method_a": a, "method_b": b, "n_datasets": len(d),
                     "effect": _effect(d, log),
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
# Friedman + post-hoc
# --------------------------------------------------------------------------------------
def ranks(piv: pd.DataFrame, higher_better: bool = True) -> pd.DataFrame:
    """Rangi metod w każdym zbiorze (1 = najlepsza, remisy: średnia ranga)."""
    return piv.rank(axis=1, ascending=not higher_better, method="average")


def friedman(piv: pd.DataFrame, higher_better: bool = True) -> dict[str, float]:
    """Test Friedmana z poprawką na remisy (jak scipy.stats.friedmanchisquare) dla tabeli
    zbiór x metoda bez braków, oraz statystyka F Imana-Davenporta (mniej konserwatywna,
    zalecana przez Demšara): F = (N - 1) chi^2 / (N (k - 1) - chi^2), df (k - 1, (k - 1)(N - 1)).
    Same remisy dają statystyki 0 i p = 1."""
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
        return {"statistic": 0.0, "p": 1.0, "F": 0.0, "p_F": 1.0, "N": N, "k": k}
    chi2 /= denom
    rest = N * (k - 1) - chi2
    F = (N - 1) * chi2 / rest if rest > 1e-12 else np.inf
    p_F = float(stats.f.sf(F, k - 1, (k - 1) * (N - 1))) if np.isfinite(F) else 0.0
    return {"statistic": float(chi2), "p": float(stats.chi2.sf(chi2, k - 1)),
            "F": float(F), "p_F": p_F, "N": N, "k": k}


def critical_difference(k: int, n: int, alpha: float) -> float:
    """Krytyczna różnica średnich rang w teście Nemenyiego (Demšar 2006)."""
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6 * n)))


def nemenyi(mean_ranks: pd.Series, n: int, alpha: float,
            omnibus_rejected: bool = True) -> pd.DataFrame:
    """Test post-hoc Nemenyiego dla wszystkich par: statystyka q = |R_a - R_b| / SE,
    p-wartość z rozkładu studentyzowanego rozstępu (kontroluje FWER sama, bez Holma).
    reject_H0 tylko gdy omnibus_rejected (Friedman odrzucił H0)."""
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
    out["reject_H0"] = (out["p"] < alpha) & omnibus_rejected
    out["better"] = np.where(~out["reject_H0"], "",
                             np.where(out["rank_a"] < out["rank_b"], out["method_a"],
                                      out["method_b"]))
    return out


def ranks_vs_control(mean_ranks: pd.Series, control: str, n: int, alpha: float,
                     omnibus_rejected: bool = True) -> pd.DataFrame:
    """Post-hoc po Friedmanie dla porównań z kontrolą (Demšar 2006, sekcja 3.2.2):
    z = (R_i - R_kontrola) / SE, SE = sqrt(k (k + 1) / (6 N)), p dwustronne z rozkładu
    normalnego, Holm po k - 1 porównaniach; reject_H0 tylko gdy Friedman odrzucił H0.
    Mniejsza ranga = lepsza."""
    k = len(mean_ranks)
    se = np.sqrt(k * (k + 1) / (6 * n))
    others = [x for x in mean_ranks.index if x != control]
    z = np.array([(mean_ranks[x] - mean_ranks[control]) / se for x in others])
    p = 2 * stats.norm.sf(np.abs(z))
    out = pd.DataFrame({"method": others, "control": control,
                        "rank": [mean_ranks[x] for x in others],
                        "rank_control": mean_ranks[control], "statistic": z, "p": p})
    out["p_holm"] = holm(out["p"].to_numpy())
    out["reject_H0"] = (out["p_holm"] < alpha) & omnibus_rejected
    out["better"] = np.where(~out["reject_H0"], "",
                             np.where(out["statistic"] < 0, out["method"], control))
    return out


def friedman_nemenyi(piv: pd.DataFrame, alpha: float, higher_better: bool = True,
                     control: str | None = None
                     ) -> tuple[dict[str, float], pd.Series, pd.DataFrame, pd.DataFrame | None]:
    """(wynik Friedmana z CD i decyzją, średnie rangi, pary Nemenyiego, rangi vs kontrola
    albo None) dla tabeli zbiór x metoda; zbiory z brakami są pomijane. Decyzja Friedmana
    (reject_H0) z testu F Imana-Davenporta; post-hoc odrzuca H0 tylko po jej odrzuceniu."""
    piv = piv.dropna()
    res = friedman(piv, higher_better)
    mean_ranks = ranks(piv, higher_better).mean().sort_values()
    res["cd"] = critical_difference(res["k"], res["N"], alpha)
    res["reject_H0"] = res["p_F"] < alpha
    nem = nemenyi(mean_ranks, res["N"], alpha, res["reject_H0"])
    vs = (ranks_vs_control(mean_ranks, control, res["N"], alpha, res["reject_H0"])
          if control is not None and control in mean_ranks else None)
    return res, mean_ranks, nem, vs
