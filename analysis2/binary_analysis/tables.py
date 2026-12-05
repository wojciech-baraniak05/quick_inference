"""Tabele wyników: każda funkcja dostaje metryki przebiegów (data.run_metrics) albo wcześniejszą
tabelę i zwraca jedną tabelę do zapisu.

- krok 0: kompletność i kontrole poprawności, T1 zbiory,
- widok C: każdy wariant na każdej komórce (średnie po przebiegach z przedziałami),
- widok A: wariant rodziny wybrany na pozostałych foldach seeda (leave-one-fold-out),
- widok B: stały budżet (najlepsze WR przy danej stracie, strata przy danym WR),
- krok 3: Friedman i CD, Wilcoxon OWN vs rodzina, Nadeau-Bengio w obrębie zbioru, W/T/L,
- krok 4: warianty uśrednione po zbiorach, zalecane warianty, cel pi a zgodność.
Testy między zbiorami biorą tylko las domyślny (class_weight = "none")."""
import numpy as np
import pandas as pd
from scipy import stats

from analysis2.binary_analysis import stats as st
from analysis2.binary_analysis.data import CELL, FAMILY_ORDER, FOREST, FULL, PROPOSED, SKLEARN

SUBSETS = ["synthetic", "real", "all"]
# metryka testu -> większa lepsza? (pełny las bierze udział w rangach WR i ΔAcc, w Dis nie:
# ma tam zawsze 0)
TEST_METRICS = {"wr": True, "d_acc": True, "dis": False}


def default_forest(t: pd.DataFrame, subset: str = "all") -> pd.DataFrame:
    t = t[t["class_weight"] == "none"]
    return t if subset == "all" else t[t["type"] == subset]


# ------------------------------------------------------------------------------------------
# krok 0 i T1
# ------------------------------------------------------------------------------------------
def run_counts(m: pd.DataFrame) -> pd.DataFrame:
    """Przebiegi na (komórka, metoda, las) wobec oczekiwanych (seedy x foldy komórki)."""
    out = m.groupby([*CELL, "method", "train_set"]).size().rename("n_runs").reset_index()
    expected = m.groupby(CELL).apply(lambda g: g["seed"].nunique() * g["fold"].nunique(),
                                     include_groups=False).rename("expected")
    out = out.join(expected, on=CELL)
    out["missing"] = out["expected"] - out["n_runs"]
    return out


def sanity_checks(m: pd.DataFrame) -> pd.DataFrame:
    """Kontrole poprawności z liczbą naruszeń. Próbka po wszystkich T drzewach ma głos pełnego
    lasu, więc musi się z nim zgadzać, poza rf_sklearn i GLEE z głosowaniem miękkim."""
    full = m[m["method"] == FULL]
    soft = (m["method"] == SKLEARN) | m["params"].str.contains('"voting": "soft"')
    checks = {
        "0 <= work_reduction <= 1": ~m["wr"].between(0, 1),
        "full_voting uses all T trees": full["trees_min"] < full["T"],
        "samples after all T trees agree with full_voting (hard voting)":
            m.loc[~soft, "dis_all_trees"] > 0,
        "y_true identical within a forest": ~m["y_true_same"],
        "acc_full identical within a forest": m.groupby(FOREST)["correct_full"].nunique() > 1,
        "no NaN metrics": m[["acc", "agree", "wr", "bal_acc"]].isna().any(axis=1),
    }
    return pd.DataFrame([{"check": name, "checked": len(bad), "violations": int(bad.sum())}
                         for name, bad in checks.items()])


def totals(m: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    v = m[m["family"].notna()]
    return pd.DataFrame({"value": {
        "datasets": m["dataset"].nunique(),
        "cells (dataset x class_weight)": len(m[CELL].drop_duplicates()),
        "families": v["family"].nunique(),
        "variants": v["method"].nunique(),
        "configurations (variant x cell)": len(v[["method", *CELL]].drop_duplicates()),
        "runs per configuration": int(counts["expected"].max()),
        "missing runs": int(counts["missing"].sum()),
        "forests": len(m[FOREST].drop_duplicates()),
    }}).rename_axis("item").reset_index()


def datasets_t1(ds: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """T1: zbiory z jakością pełnego lasu (las domyślny, średnia po przebiegach)."""
    full = default_forest(m[(m["method"] == FULL) & (m["train_set"] == "train")])
    quality = full.groupby("dataset")[["acc", "bal_acc", "mcc"]].mean().add_suffix("_full")
    t1 = ds.join(quality, on="dataset")
    t1["imbalanced"] = t1["minority_share"] < 0.2
    return t1.sort_values(["type", "acc_full"], ascending=False)


# ------------------------------------------------------------------------------------------
# widoki C, A, B
# ------------------------------------------------------------------------------------------
def summarize(runs: pd.DataFrame, alpha: float) -> dict:
    """Średnie po przebiegach z przedziałem 1 - alpha: Nadeau-Bengio dla metryk
    nieograniczonych i różnic, BCa dla wr i dis."""
    out = {"n_runs": len(runs)}
    ratio = runs["test_train_ratio"].mean()
    for metric in ["acc", "d_acc", "bal_acc", "d_bal_acc", "mcc", "d_mcc", "agree", "wr", "dis"]:
        if metric in ("wr", "dis"):
            ci = st.bca(runs[metric], alpha)
        else:
            ci = st.nadeau_bengio(runs[metric], ratio, alpha)
        out.update({f"{metric}_mean": ci["mean"], f"{metric}_lo": ci["lo"],
                    f"{metric}_hi": ci["hi"]})
    return out


def view_c(m: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Widok C: wiersz na (wariant, komórka) ze średnimi po 25 przebiegach."""
    variants = m[m["family"].notna()]
    keys = ["family", "method", "param_name", "param_value", "is_default", "pi", "type", *CELL]
    return pd.DataFrame([{**dict(zip(keys, key)), **summarize(runs, alpha)}
                         for key, runs in variants.groupby(keys, dropna=False, sort=False)])


def choose(runs: pd.DataFrame, target: float) -> tuple[str, str]:
    """Wariant o największym wr przy agree >= target, licząc oba na zsumowanych próbkach
    podanych przebiegów. Remis: większa zgodność, potem wariant domyślny. Gdy żaden nie
    spełnia warunku: największa zgodność, status "unreached"."""
    s = runs.groupby("method").agg(n=("n", "sum"), agree=("n_agree", "sum"),
                                   trees=("trees_sum", "sum"), T=("T", "first"),
                                   is_default=("is_default", "first"))
    s["agree"] /= s["n"]
    s["wr"] = 1 - s["trees"] / (s["T"] * s["n"])
    s = s.reset_index()
    feasible = s[s["agree"] >= target]
    if len(feasible):
        best = feasible.sort_values(["wr", "agree", "is_default", "method"],
                                    ascending=[False, False, False, True])
        return best["method"].iloc[0], "reached"
    return s.sort_values(["agree", "wr"], ascending=False)["method"].iloc[0], "unreached"


def view_a(m: pd.DataFrame, target: float) -> pd.DataFrame:
    """Widok A: dla każdej (rodzina, komórka, seed, fold f) wariant wybrany na pozostałych
    foldach seeda i jego metryki na foldzie f."""
    rows = []
    for _, seed_runs in m[m["family"].notna()].groupby(["family", *CELL, "seed"], sort=False):
        for fold in sorted(seed_runs["fold"].unique()):
            selected, status = choose(seed_runs[seed_runs["fold"] != fold], target)
            test = seed_runs[(seed_runs["fold"] == fold) & (seed_runs["method"] == selected)]
            rows.append(test.iloc[0].to_dict() | {"selected": selected, "status": status})
    columns = ["family", *CELL, "type", "seed", "fold", "selected", "status", "acc", "acc_full",
               "d_acc", "bal_acc", "d_bal_acc", "mcc", "d_mcc", "agree", "dis", "wr",
               "test_train_ratio"]
    return pd.DataFrame(rows)[columns]


def with_full_forest(tuned: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """Przebiegi widoku A z dopisanym pełnym lasem jako rodziną odniesienia."""
    full = m[(m["method"] == FULL) & (m["train_set"] == "train")]
    full = full.assign(family=FULL, selected=FULL, status="reference")
    return pd.concat([tuned, full[tuned.columns]], ignore_index=True)


def tuned_summary(runs: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """T2: średnie widoku A po przebiegach na (rodzina, komórka) i wariant wybierany
    najczęściej."""
    return pd.DataFrame([
        {"family": family, "dataset": dataset, "class_weight": cw, "type": g["type"].iloc[0],
         **summarize(g, alpha), "share_reached": (g["status"] != "unreached").mean(),
         "most_selected": g["selected"].mode().iloc[0]}
        for (family, dataset, cw), g in runs.groupby(["family", *CELL], sort=False)])


def view_b(c: pd.DataFrame) -> pd.DataFrame:
    """Widok B ze średnich widoku C. Rodzina zawsze może nie zatrzymywać się wcześnie, więc
    do jej punktów dochodzi pełny las (wr = 0, d_acc = 0, agree = 1).
    - wr_at_agree_<a>, wr_at_loss_<l>pp: największe wr przy zgodności >= a / stracie <= l,
    - d_acc_at_wr_<w>, dis_at_wr_<w>: najlepsze wśród wariantów z wr >= w (bez interpolacji:
      fronty mają 2-4 punkty, a interpolacja dawałaby warianty, których nie ma)."""
    full = {"method": FULL, "wr_mean": 0.0, "d_acc_mean": 0.0, "agree_mean": 1.0}
    rows = []
    for (family, dataset, cw, kind), pts in c.groupby(["family", *CELL, "type"], sort=False):
        pts = pd.concat([pts, pd.DataFrame([full])], ignore_index=True)
        row = {"family": family, "dataset": dataset, "class_weight": cw, "type": kind}
        budgets = {"agree_0.98": pts["agree_mean"] >= 0.98,
                   "agree_0.99": pts["agree_mean"] >= 0.99,
                   "loss_0.5pp": pts["d_acc_mean"] >= -0.005,
                   "loss_1pp": pts["d_acc_mean"] >= -0.01}
        for name, ok in budgets.items():
            best = pts[ok].sort_values("wr_mean").iloc[-1]
            row[f"wr_at_{name}"], row[f"variant_at_{name}"] = best["wr_mean"], best["method"]
        for w in [0.5, 0.75]:
            ok = pts[pts["wr_mean"] >= w]
            row[f"d_acc_at_wr_{w:g}"] = ok["d_acc_mean"].max() if len(ok) else np.nan
            row[f"dis_at_wr_{w:g}"] = 1 - ok["agree_mean"].max() if len(ok) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------
# krok 3: testy
# ------------------------------------------------------------------------------------------
def rank_tests(summary: pd.DataFrame, alpha: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Friedman na średnich zbiorów i średnie rangi (1 = najlepsza) z CD Nemenyiego, na
    (podzbiór, metryka)."""
    tests, ranks = [], []
    for subset in SUBSETS:
        for metric, higher_better in TEST_METRICS.items():
            data = default_forest(summary, subset)
            if metric == "dis":
                data = data[data["family"] != FULL]
            table = data.pivot(index="dataset", columns="family", values=f"{metric}_mean")
            N, k = table.shape
            chi2, p = stats.friedmanchisquare(*[table[col] for col in table])
            cd = st.critical_difference(k, N, alpha)
            tests.append({"subset": subset, "metric": metric, "N": N, "k": k, "chi2": chi2,
                          "p": p, "significant": p < alpha, "cd": cd})
            mean_ranks = table.rank(axis=1, ascending=not higher_better).mean()
            ranks += [{"subset": subset, "metric": metric, "method": method, "mean_rank": r,
                       "N": N, "cd": cd} for method, r in mean_ranks.sort_values().items()]
    return pd.DataFrame(tests), pd.DataFrame(ranks)


def wilcoxon_vs_proposed(summary: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Wilcoxon OWN vs każda rodzina po zbiorach, Holm w obrębie (podzbiór, metryka); efekt:
    średnia różnica OWN - rodzina z przedziałem t i korelacja rangowo-dwuseryjna.
    min_possible_p = 2 / 2^N: przy małym N test nie może być istotny po Holmie."""
    rows = []
    for subset in SUBSETS:
        for metric in TEST_METRICS:
            table = default_forest(summary, subset).pivot(index="dataset", columns="family",
                                                          values=f"{metric}_mean")
            part = []
            for other in table.columns.drop(PROPOSED):
                d = table[PROPOSED] - table[other]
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


def within_dataset(runs: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """OWN - rodzina na każdej komórce, pary = te same (seed, fold), test t Nadeau-Bengio,
    Holm po komórkach w obrębie (rodzina, metryka). Werdykt z perspektywy OWN: win / loss,
    gdy przedział różnicy nie zawiera 0, inaczej tie."""
    key = [*CELL, "seed", "fold"]
    own = runs[runs["family"] == PROPOSED].set_index(key)
    rows = []
    for other in [f for f in [*FAMILY_ORDER, FULL] if f != PROPOSED]:
        theirs = runs[runs["family"] == other].set_index(key)
        for metric, higher_better in TEST_METRICS.items():
            diff = own[metric] - theirs[metric]
            for (dataset, cw), d in diff.groupby(level=CELL):
                ci = st.nadeau_bengio(d, own.loc[d.index, "test_train_ratio"].mean(), alpha)
                verdict = "tie"
                if ci["lo"] > 0 or ci["hi"] < 0:
                    verdict = "win" if (ci["lo"] > 0) == higher_better else "loss"
                rows.append({"other": other, "metric": metric, "dataset": dataset,
                             "class_weight": cw, "type": own.loc[d.index, "type"].iloc[0],
                             "mean_diff": ci["mean"], "diff_lo": ci["lo"],
                             "diff_hi": ci["hi"], "p": ci["p"], "verdict": verdict})
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby(["other", "metric"])["p"].transform(st.holm)
    return out


def win_tie_loss(within: pd.DataFrame) -> pd.DataFrame:
    """Liczba zbiorów (las domyślny), na których OWN wygrywa / remisuje / przegrywa."""
    parts = []
    for subset in SUBSETS:
        data = default_forest(within, subset)
        wtl = pd.crosstab([data["other"], data["metric"]], data["verdict"])
        parts.append(wtl.reindex(columns=["win", "tie", "loss"], fill_value=0)
                     .reset_index().assign(subset=subset))
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------------
# krok 4: parametry
# ------------------------------------------------------------------------------------------
def sensitivity(c: pd.DataFrame, target: float, loss: float) -> pd.DataFrame:
    """Każdy wariant uśredniony po zbiorach (las domyślny) i odsetek zbiorów, na których
    spełnia agree >= target oraz d_acc >= -loss."""
    keys = ["family", "method", "param_name", "param_value", "is_default", "pi"]
    g = default_forest(c).groupby(keys, dropna=False, sort=False)
    out = g[["wr_mean", "d_acc_mean", "agree_mean"]].mean()
    out["n_datasets"] = g.size()
    out["share_agree_ok"] = g["agree_mean"].apply(lambda s: (s >= target).mean())
    out["share_loss_ok"] = g["d_acc_mean"].apply(lambda s: (s >= -loss).mean())
    out["worst_agree"] = g["agree_mean"].min()
    return out.reset_index()


def recommended(tuned: pd.DataFrame, c: pd.DataFrame, target: float) -> pd.DataFrame:
    """T5: na rodzinę wariant najczęściej wybierany w widoku A (las domyślny), jak często,
    i zbiory, na których jego średnia zgodność < target."""
    rows = []
    for family, g in default_forest(tuned).groupby("family", sort=False):
        share = g["selected"].value_counts(normalize=True)
        means = default_forest(c[c["method"] == share.index[0]])
        failing = means.loc[means["agree_mean"] < target, "dataset"]
        rows.append({"family": family, "recommended": share.index[0],
                     "share_selected": share.iloc[0], "variants_ever_selected": len(share),
                     "wr_mean": means["wr_mean"].mean(), "d_acc_mean": means["d_acc_mean"].mean(),
                     "agree_min": means["agree_mean"].min(),
                     "datasets_failing": ", ".join(failing)})
    return pd.DataFrame(rows)


def pi_target(c: pd.DataFrame) -> pd.DataFrame:
    """Cel pi a średnia zgodność na zbiorach (las domyślny); significantly_below: górna
    granica przedziału Nadeau-Bengio < pi."""
    rows = []
    for (family, method, pi), d in default_forest(c[c["pi"].notna()]).groupby(
            ["family", "method", "pi"], sort=False):
        rows.append({"family": family, "method": method, "pi": pi,
                     "agree_mean": d["agree_mean"].mean(), "agree_min": d["agree_mean"].min(),
                     "worst_dataset": d.loc[d["agree_mean"].idxmin(), "dataset"],
                     "below_pi": int((d["agree_mean"] < pi).sum()),
                     "significantly_below": int((d["agree_hi"] < pi).sum())})
    return pd.DataFrame(rows)
