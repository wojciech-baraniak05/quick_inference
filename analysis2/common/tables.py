"""Tabele wyników wspólne dla zadań: każda funkcja dostaje metryki przebiegów (run_metrics
zadania), czasy (data.speed) albo wcześniejszą tabelę i zwraca jedną tabelę do zapisu.
Jednostką porównania jest metoda (wariant z setup.methods) z pełnym lasem jako odniesieniem.

- krok 0: kompletność i kontrole poprawności,
- T2: każda metoda na każdej komórce (średnie po przebiegach z przedziałami),
- krok 3: Friedman i CD, Wilcoxon PROPOSED vs metoda, Nadeau-Bengio w obrębie zbioru, W/T/L
  (PROPOSED w opisach = setup.proposed),
- krok 4: metody uśrednione po zbiorach, cel pi a zgodność,
- T6: przyspieszenie predykcji względem pełnego lasu.
Testy między zbiorami biorą tylko las domyślny (las losowy bez wag klas,
data.is_default_forest)."""
import pandas as pd
from scipy import stats

from analysis2.common import stats as st
from analysis2.common.data import CELL, FOREST, SKLEARN, Setup, is_default_forest

SUBSETS = ["synthetic", "real", "all"]


def default_forest(t: pd.DataFrame, subset: str = "all") -> pd.DataFrame:
    t = t[is_default_forest(t)]
    return t if subset == "all" else t[t["type"] == subset]


# ------------------------------------------------------------------------------------------
# krok 0
# ------------------------------------------------------------------------------------------
def run_counts(m: pd.DataFrame) -> pd.DataFrame:
    """Przebiegi na (komórka, metoda, las) wobec oczekiwanych (seedy x foldy komórki)."""
    out = m.groupby([*CELL, "method", "train_set"]).size().rename("n_runs").reset_index()
    expected = m.groupby(CELL).apply(lambda g: g["seed"].nunique() * g["fold"].nunique(),
                                     include_groups=False).rename("expected")
    out = out.join(expected, on=CELL)
    out["missing"] = out["expected"] - out["n_runs"]
    return out


def sanity_checks(m: pd.DataFrame, setup: Setup, exempt: pd.Series) -> pd.DataFrame:
    """Kontrole poprawności z liczbą naruszeń. Próbka po wszystkich T drzewach ma wynik pełnego
    lasu, więc musi się z nim zgadzać; exempt: wiersze metod, których to nie dotyczy (głos
    miękki)."""
    full = m[m["method"] == setup.full]
    checks = {
        "0 <= work_reduction <= 1": ~m["wr"].between(0, 1),
        f"{setup.full} uses all T trees": full["trees_min"] < full["T"],
        f"samples after all T trees agree with {setup.full}":
            m.loc[~exempt, "dis_all_trees"] > 0,
        "y_true identical within a forest": ~m["y_true_same"],
        "no NaN metrics": m[setup.metrics].isna().any(axis=1),
    }
    return pd.DataFrame([{"check": name, "checked": len(bad), "violations": int(bad.sum())}
                         for name, bad in checks.items()])


def totals(m: pd.DataFrame, counts: pd.DataFrame, setup: Setup) -> pd.DataFrame:
    v = m[m["method"] != setup.full]
    return pd.DataFrame({"value": {
        "datasets": m["dataset"].nunique(),
        "cells (dataset x forest variant)": len(m[CELL].drop_duplicates()),
        f"methods (without {setup.full})": v["method"].nunique(),
        "configurations (method x cell)": len(v[["method", *CELL]].drop_duplicates()),
        "runs per configuration": int(counts["expected"].max()),
        "missing runs": int(counts["missing"].sum()),
        "forests": len(m[FOREST].drop_duplicates()),
    }}).rename_axis("item").reset_index()


# ------------------------------------------------------------------------------------------
# T2
# ------------------------------------------------------------------------------------------
def summarize(runs: pd.DataFrame, setup: Setup, alpha: float) -> dict:
    """Średnie po przebiegach z przedziałem 1 - alpha: Nadeau-Bengio dla metryk
    nieograniczonych i różnic, BCa dla setup.bounded (np. wr, dis)."""
    out = {"n_runs": len(runs)}
    ratio = runs["test_train_ratio"].mean()
    for metric in setup.metrics:
        if metric in setup.bounded:
            ci = st.bca(runs[metric], alpha)
        else:
            ci = st.nadeau_bengio(runs[metric], ratio, alpha)
        out.update({f"{metric}_mean": ci["mean"], f"{metric}_lo": ci["lo"],
                    f"{metric}_hi": ci["hi"]})
    return out


def main_table(m: pd.DataFrame, setup: Setup, alpha: float) -> pd.DataFrame:
    """T2: wiersz na (metoda, komórka) ze średnimi po przebiegach, z pełnym lasem."""
    keys = ["method", "family", "pi", "type", *CELL]
    return pd.DataFrame([{**dict(zip(keys, key)), **summarize(runs, setup, alpha)}
                         for key, runs in m.groupby(keys, dropna=False, sort=False)])


# ------------------------------------------------------------------------------------------
# krok 3: testy
# ------------------------------------------------------------------------------------------
def rank_tests(summary: pd.DataFrame, setup: Setup,
               alpha: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Friedman na średnich zbiorów i średnie rangi (1 = najlepsza) z CD Nemenyiego, na
    (podzbiór, metryka)."""
    tests, ranks = [], []
    for subset in SUBSETS:
        for metric, higher_better in setup.tests.items():
            data = default_forest(summary, subset)
            if metric == setup.distance:
                data = data[data["method"] != setup.full]
            table = data.pivot(index="dataset", columns="method", values=f"{metric}_mean")
            N, k = table.shape
            chi2, p = stats.friedmanchisquare(*[table[col] for col in table])
            cd = st.critical_difference(k, N, alpha)
            tests.append({"subset": subset, "metric": metric, "N": N, "k": k, "chi2": chi2,
                          "p": p, "significant": p < alpha, "cd": cd})
            mean_ranks = table.rank(axis=1, ascending=not higher_better).mean()
            ranks += [{"subset": subset, "metric": metric, "method": method, "mean_rank": r,
                       "N": N, "cd": cd} for method, r in mean_ranks.sort_values().items()]
    return pd.DataFrame(tests), pd.DataFrame(ranks)


def wilcoxon_vs_proposed(summary: pd.DataFrame, setup: Setup,
                         alpha: float) -> pd.DataFrame:
    """Wilcoxon PROPOSED vs każda metoda po zbiorach, Holm w obrębie (podzbiór, metryka);
    efekt: średnia różnica PROPOSED - metoda z przedziałem t i korelacja rangowo-dwuseryjna.
    min_possible_p = 2 / 2^N: przy małym N test nie może być istotny po Holmie."""
    rows = []
    for subset in SUBSETS:
        for metric in setup.tests:
            table = default_forest(summary, subset).pivot(index="dataset", columns="method",
                                                          values=f"{metric}_mean")
            part = []
            for other in table.columns.drop(setup.proposed):
                d = table[setup.proposed] - table[other]
                lo, hi = st.t_interval(d, alpha)
                p = 1.0 if (d == 0).all() else stats.wilcoxon(d).pvalue
                part.append({"subset": subset, "metric": metric, "other": other, "N": len(d),
                             "mean_diff": d.mean(), "diff_lo": lo, "diff_hi": hi,
                             "rank_biserial": st.rank_biserial(d), "p": p,
                             "min_possible_p": 2 / 2 ** len(d)})
            part = pd.DataFrame(part)
            part["p_holm"] = st.holm(part["p"])
            part["significant"] = part["p_holm"] < alpha
            rows.append(part)
    return pd.concat(rows, ignore_index=True)


def within_dataset(m: pd.DataFrame, setup: Setup, alpha: float) -> pd.DataFrame:
    """PROPOSED - metoda na każdej komórce, pary = te same (seed, fold), test t
    Nadeau-Bengio, Holm po komórkach w obrębie (metoda, metryka). Werdykt z perspektywy
    PROPOSED: win / loss, gdy przedział różnicy nie zawiera 0, inaczej tie."""
    key = [*CELL, "seed", "fold"]
    own = m[m["method"] == setup.proposed].set_index(key)
    rows = []
    for other in [x for x in [*setup.methods, setup.full] if x != setup.proposed]:
        theirs = m[m["method"] == other].set_index(key)
        for metric, higher_better in setup.tests.items():
            diff = own[metric] - theirs[metric]
            for cell, d in diff.groupby(level=CELL):
                ci = st.nadeau_bengio(d, own.loc[d.index, "test_train_ratio"].mean(), alpha)
                verdict = "tie"
                if ci["lo"] > 0 or ci["hi"] < 0:
                    verdict = "win" if (ci["lo"] > 0) == higher_better else "loss"
                rows.append({"other": other, "metric": metric, **dict(zip(CELL, cell)),
                             "type": own.loc[d.index, "type"].iloc[0],
                             "mean_diff": ci["mean"], "diff_lo": ci["lo"],
                             "diff_hi": ci["hi"], "p": ci["p"], "verdict": verdict})
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby(["other", "metric"])["p"].transform(st.holm)
    return out


def win_tie_loss(within: pd.DataFrame) -> pd.DataFrame:
    """Liczba zbiorów (las domyślny), na których PROPOSED wygrywa / remisuje / przegrywa."""
    parts = []
    for subset in SUBSETS:
        data = default_forest(within, subset)
        wtl = pd.crosstab([data["other"], data["metric"]], data["verdict"])
        parts.append(wtl.reindex(columns=["win", "tie", "loss"], fill_value=0)
                     .reset_index().assign(subset=subset))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------------
# krok 4: metody uśrednione po zbiorach
# ------------------------------------------------------------------------------------------
def sensitivity(t2: pd.DataFrame, setup: Setup, target: float, loss: float) -> pd.DataFrame:
    """Każda metoda uśredniona po zbiorach (las domyślny) i odsetek zbiorów, na których
    spełnia agree >= target oraz różnicę jakości (setup.quality) >= -loss."""
    g = default_forest(t2[t2["method"] != setup.full]).groupby(["method", "family", "pi"],
                                                          dropna=False, sort=False)
    quality = f"{setup.quality}_mean"
    out = g[["wr_mean", quality, "agree_mean"]].mean()
    out["n_datasets"] = g.size()
    out["share_agree_ok"] = g["agree_mean"].apply(lambda s: (s >= target).mean())
    out["share_loss_ok"] = g[quality].apply(lambda s: (s >= -loss).mean())
    out["worst_agree"] = g["agree_mean"].min()
    return out.reset_index()


def pi_target(t2: pd.DataFrame) -> pd.DataFrame:
    """Cel pi a średnia zgodność na zbiorach (las domyślny); significantly_below: górna
    granica przedziału Nadeau-Bengio < pi."""
    rows = []
    for (method, pi), d in default_forest(t2[t2["pi"].notna()]).groupby(
            ["method", "pi"], sort=False):
        rows.append({"method": method, "pi": pi,
                     "agree_mean": d["agree_mean"].mean(), "agree_min": d["agree_mean"].min(),
                     "worst_dataset": d.loc[d["agree_mean"].idxmin(), "dataset"],
                     "below_pi": int((d["agree_mean"] < pi).sum()),
                     "significantly_below": int((d["agree_hi"] < pi).sum())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# T6: prędkość predykcji
# ------------------------------------------------------------------------------------------
def speed_summary(t: pd.DataFrame, setup: Setup) -> pd.DataFrame:
    """Wiersz na (scenariusz, metoda): przyspieszenie względem pełnego lasu po lasach
    (średnia, mediana, kwartyle, IQR) i średni czas na próbkę."""
    rows = []
    for (mode, method), g in t.groupby(["mode", "method"], sort=False):
        q1, median, q3 = g["speedup"].quantile([0.25, 0.5, 0.75])
        rows.append({"mode": mode, "method": method, "n_forests": len(g),
                     "speedup_mean": g["speedup"].mean(), "speedup_median": median,
                     "speedup_q1": q1, "speedup_q3": q3, "speedup_iqr": q3 - q1,
                     "us_per_sample_mean": g["us_per_sample"].mean()})
    return sort_methods(pd.DataFrame(rows), setup, ["mode"])


def speed_per_dataset(t: pd.DataFrame, setup: Setup) -> pd.DataFrame:
    """Średnie przyspieszenie na (scenariusz, zbiór, metoda) po foldach."""
    out = t.groupby(["mode", "dataset", "method"])["speedup"].agg(["mean", "count"])
    out = out.rename(columns={"mean": "speedup_mean", "count": "n_folds"}).reset_index()
    return sort_methods(out, setup, ["mode", "dataset"])


def sort_methods(table: pd.DataFrame, setup: Setup, by: list[str]) -> pd.DataFrame:
    """Sortowanie po kolumnach by, a w nich metody w kolejności setup.methods, pełny las,
    rf_sklearn."""
    order = {m: i for i, m in enumerate([*setup.methods, setup.full, SKLEARN])}
    return (table.assign(_order=table["method"].map(order))
            .sort_values([*by, "_order"]).drop(columns="_order").reset_index(drop=True))
