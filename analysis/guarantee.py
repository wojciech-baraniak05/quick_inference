"""Czy gwarancja agree_full >= pi zachodzi? Niezależna analiza pliku zgodności (binarnego).

    python -m analysis.guarantee                       (z katalogu głównego repozytorium)
    python -m analysis.guarantee --results PATH --margins PATH --alpha 0.05

Moduł napisany celowo bez korzystania z reszty analysis/ (tylko czytniki benchmark.storage),
żeby był niezależnym sprawdzeniem analysis.report. Plan analizy:

1. Gwarancja (część potwierdzająca). Dla każdej metody z pi i każdego zbioru: zgodność
   z pełnym lasem liczona na poziomie przebiegu (las = jednostka, bo próbki jednego przebiegu
   dzielą las, a każda próbka jest testowana raz na seed). Test t Nadeau-Bengio (wariancja
   x (1/J + n_test/n_train)) dla nakładających się zbiorów uczących przy powtórzonej CV.
   - "holds": H0 agree <= pi przeciw H1 agree > pi; metoda dotrzymuje gwarancji na zbiorach
     domyślnego lasu, gdy H0 odrzucamy na KAŻDYM (test przecięcia-sumy, IUT: bez poprawki).
   - "violation": H0 agree >= pi przeciw H1 agree < pi, poprawka Holma po zbiorach.
   Obok zgodność wśród próbek zatrzymanych wcześnie (n_used < T): zgodność brzegowa jest
   rozcieńczona próbkami łatwymi i tymi, które przeszły wszystkie drzewa.
2. Koszt (eksploracyjnie): n_used / T dla wariantów domyślnych rodzin przy pi = 0.98,
   Friedman na 19 zbiorach + Wilcoxon OWN vs każda rodzina z poprawką Holma.
3. Odniesienia: niezgodność rf_sklearn (głosowanie miękkie) z full_voting; zgodność na klasie
   mniejszościowej dla zbiorów niezrównoważonych.
4. Marginesy (gdy jest plik z configs/agreement/binary/margins.toml): zgodność w przedziałach
   marginesu głosowania pełnego lasu |głosy_1 - głosy_0|.

Wyniki: tabele na ekranie i pliki CSV w data/results/report/guarantee/."""
import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from benchmark.paths import REPORT_DIR, RESULTS_DIR
from benchmark.storage import iter_runs, proba_matrix

# klucz lasu: jeden przebieg (dataset, seed, fold) może mieć kilka lasów (class_weight,
# train_set); tak też łączymy plik wyników z plikiem marginesów
FOREST_KEY = ["dataset", "class_weight", "seed", "fold", "train_set"]
CELL = ["dataset", "class_weight"]                 # komórka testu: zbiór i wariant lasu
REFERENCE = {"full_voting", "rf_sklearn"}
# warianty domyślne rodzin przy pi = 0.98 (porównanie kosztu)
FAMILY_DEFAULTS = ["IB_pi98", "HYPER_pi98", "GLEE_pi98_rand", "OWN_lam0.5_pi98",
                   "OWN_lam0.5_pi98_glee", "MARGINPI_pi98", "MARGINWC_pi98"]
OWN = "OWN_lam0.5_pi98"
# przedziały marginesu (T nieparzyste, więc margines binarny jest nieparzysty, 1..T)
MARGIN_EDGES = [1, 11, 31, 61, 101, 201, 10**9]
MARGIN_LABELS = ["1-9", "11-29", "31-59", "61-99", "101-199", "201+"]


# ------------------------------------------------------------------------------------------
# testy
# ------------------------------------------------------------------------------------------
def holm(p: Sequence[float]) -> np.ndarray:
    """p-wartości skorygowane metodą Holma (NaN pomijane, zostają NaN)."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    idx = np.flatnonzero(~np.isnan(p))
    order = idx[np.argsort(p[idx])]
    running, m = 0.0, len(order)
    for i, j in enumerate(order):
        running = max(running, (m - i) * p[j])
        out[j] = min(1.0, running)
    return out


def corrected_t(agree: np.ndarray, n: np.ndarray, ratio: float, pi: float,
                alpha: float) -> dict[str, float]:
    """Test t Nadeau-Bengio dla zgodności przebiegów (agree[r], n[r] próbek w przebiegu r).

    Wariancja średniej z J przebiegów: (1/J + n_test/n_train) * s^2. Gdy wszystkie przebiegi
    mają tę samą zgodność (np. zero niezgodności), s = 0; wtedy błąd standardowy ma dolne
    ograniczenie z czystego losowania próbek: sqrt(p (1 - p) / N), p = (D + 0.5) / (N + 1)."""
    ok = n > 0
    agree, n = agree[ok], n[ok]
    J = len(agree)
    if J < 2:
        return {"runs": J, "mean": np.nan, "se": np.nan, "lcb": np.nan, "ucb": np.nan,
                "p_holds": np.nan, "p_violation": np.nan}
    mean = float(agree.mean())
    s2 = float(agree.var(ddof=1))
    N = float(n.sum())
    D = float(((1 - agree) * n).sum())
    p_dis = (D + 0.5) / (N + 1)
    se = max(np.sqrt((1 / J + ratio) * s2), np.sqrt(p_dis * (1 - p_dis) / N))
    q = stats.t.ppf(1 - alpha, J - 1)
    t = (mean - pi) / se
    return {"runs": J, "mean": mean, "se": se, "lcb": mean - q * se, "ucb": mean + q * se,
            "p_holds": float(stats.t.sf(t, J - 1)),           # H0: agree <= pi
            "p_violation": float(stats.t.cdf(t, J - 1))}      # H0: agree >= pi


# ------------------------------------------------------------------------------------------
# przejście po pliku (przebieg po przebiegu)
# ------------------------------------------------------------------------------------------
def forest_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    cw = row["class_weight"]
    cw = "none" if cw is None or (isinstance(cw, float) and np.isnan(cw)) else cw
    return (row["dataset"], cw, int(row["seed"]), int(row["fold"]), row["train_set"])


def load_margins(path: Path) -> dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, Any]]:
    """Margines głosowania pełnego lasu na próbkę: klucz lasu -> (test_idx, margines, etykieta
    z argmax głosów). Z wierszy full_voting pliku z save_proba = true."""
    out = {}
    for df in iter_runs(path, columns=["mode", "method", "y_proba", "proba_classes",
                                       "test_idx"]):
        for _, row in df[(df["method"] == "full_voting") & (df["mode"] == "batch")].iterrows():
            P = proba_matrix(row)
            if P is None or P.shape[1] != 2:
                continue
            T = int(row["T"])
            margin = np.rint(T * np.abs(P[:, 1] - P[:, 0])).astype(np.int32)
            label = np.asarray(row["proba_classes"])[P.argmax(1)]
            out[forest_key(row)] = (np.asarray(row["test_idx"]), margin, label)
    return out


def collect(path: Path, margins: Mapping[tuple[Any, ...], Any] | None) -> tuple[pd.DataFrame,
                                                                                  pd.DataFrame,
                                                                                  dict[str, int]]:
    """Liczniki na (las, metoda): próbki, niezgodności z full_voting, zatrzymane wcześnie,
    poprawne, klasa mniejszościowa; oraz liczniki w przedziałach marginesu."""
    rows: list[dict[str, Any]] = []
    mrows: list[dict[str, Any]] = []
    check = {"forests": 0, "joined": 0, "idx_mismatch": 0, "label_mismatch": 0}
    cols = ["mode", "method", "pi", "y_true", "y_pred", "n_used"]
    if margins is not None:
        cols.append("test_idx")
    for df in iter_runs(path, columns=cols):
        df = df[df["mode"] == "batch"]
        full = df[df["method"] == "full_voting"]
        if full.empty:
            continue
        first = full.iloc[0]
        key = forest_key(first)
        T = int(first["T"])
        y_true = np.asarray(first["y_true"])
        full_pred = np.asarray(first["y_pred"])
        labels, counts = np.unique(y_true, return_counts=True)
        minority = y_true == labels[counts.argmin()]
        check["forests"] += 1

        bins = None
        if margins is not None and key in margins:
            idx, margin, label = margins[key]
            if not np.array_equal(idx, np.asarray(first["test_idx"])):
                check["idx_mismatch"] += 1
            else:
                check["joined"] += 1
                check["label_mismatch"] += int((label != full_pred).sum())
                bins = np.digitize(margin, MARGIN_EDGES) - 1

        base = dict(zip(FOREST_KEY, key))
        base.update(T=T, n_train=int(first["n_train"]))
        for _, row in df.iterrows():
            y_pred = np.asarray(row["y_pred"])
            n_used = np.asarray(row["n_used"])
            dis = y_pred != full_pred
            stopped = n_used < T
            rows.append({**base, "method": row["method"], "pi": row["pi"],
                         "n": len(y_pred), "dis": int(dis.sum()),
                         "n_stop": int(stopped.sum()), "dis_stop": int((dis & stopped).sum()),
                         "used": float(n_used.sum()) / T,
                         "correct": int((y_pred == y_true).sum()),
                         "n_min": int(minority.sum()), "dis_min": int((dis & minority).sum())})
            if bins is not None:
                n_bin = np.bincount(bins, minlength=len(MARGIN_LABELS))
                d_bin = np.bincount(bins, weights=dis, minlength=len(MARGIN_LABELS))
                for b, lab in enumerate(MARGIN_LABELS):
                    mrows.append({**base, "method": row["method"], "pi": row["pi"],
                                  "bin": lab, "n": int(n_bin[b]), "dis": int(d_bin[b])})
    return pd.DataFrame(rows), pd.DataFrame(mrows), check


# ------------------------------------------------------------------------------------------
# 1. gwarancja
# ------------------------------------------------------------------------------------------
def guarantee_cells(runs: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Test na komórkę (metoda, zbiór, wariant lasu): zgodność brzegowa i wśród zatrzymanych."""
    out = []
    tested = runs[runs["pi"].notna() & ~runs["method"].isin(REFERENCE)]
    for (method, ds, cw), g in tested.groupby(["method", *CELL], sort=True):
        pi = float(g["pi"].iloc[0])
        ratio = float((g["n"] / g["n_train"]).mean())
        marg = corrected_t(1 - g["dis"].to_numpy() / g["n"].to_numpy(), g["n"].to_numpy(),
                           ratio, pi, alpha)
        n_stop = g["n_stop"].to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            a_stop = np.where(n_stop > 0, 1 - g["dis_stop"].to_numpy() / n_stop, np.nan)
        stop = corrected_t(np.nan_to_num(a_stop), n_stop, ratio, pi, alpha)
        out.append({"method": method, "dataset": ds, "class_weight": cw, "pi": pi,
                    "runs": marg["runs"], "agree": marg["mean"], "lcb": marg["lcb"],
                    "p_holds": marg["p_holds"], "p_violation": marg["p_violation"],
                    "stopped_share": n_stop.sum() / g["n"].sum(),
                    "agree_stopped": stop["mean"], "lcb_stopped": stop["lcb"],
                    "trees_used": g["used"].sum() / g["n"].sum()})
    cells = pd.DataFrame(out)
    # Holm po zbiorach domyślnego lasu, osobno dla każdej metody
    cells["p_violation_holm"] = np.nan
    default = cells["class_weight"] == "none"
    for _, g in cells[default].groupby("method"):
        cells.loc[g.index, "p_violation_holm"] = holm(g["p_violation"].to_numpy())
    return cells


def guarantee_summary(cells: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Werdykt IUT na metodę: gwarancja zachodzi, gdy H0 agree <= pi odrzucone na każdym
    zbiorze domyślnego lasu."""
    out = []
    for method, g in cells[cells["class_weight"] == "none"].groupby("method"):
        worst = g.loc[g["lcb"].idxmin()]
        worst_stop = g.loc[g["lcb_stopped"].idxmin()] if g["lcb_stopped"].notna().any() else None
        out.append({"method": method, "pi": g["pi"].iloc[0], "datasets": len(g),
                    "holds_all (IUT)": bool((g["p_holds"] < alpha).all()),
                    "not_shown": int((g["p_holds"] >= alpha).sum()),
                    "violations (Holm)": int((g["p_violation_holm"] < alpha).sum()),
                    "min_agree": g["agree"].min(),
                    "worst_dataset": worst["dataset"], "worst_lcb": worst["lcb"],
                    "min_agree_stopped": g["agree_stopped"].min(),
                    "worst_stopped_dataset": (worst_stop["dataset"] if worst_stop is not None
                                              else None),
                    "trees_used": g["trees_used"].mean()})
    return pd.DataFrame(out).sort_values(["holds_all (IUT)", "method"])


# ------------------------------------------------------------------------------------------
# 2. koszt (eksploracyjnie)
# ------------------------------------------------------------------------------------------
def cost_comparison(cells: pd.DataFrame, alpha: float) -> tuple[pd.DataFrame, pd.DataFrame,
                                                                 str]:
    """Friedman i Wilcoxon (OWN vs każda rodzina) na n_used / T, zbiory domyślnego lasu."""
    g = cells[(cells["class_weight"] == "none") & cells["method"].isin(FAMILY_DEFAULTS)]
    wide = g.pivot(index="dataset", columns="method", values="trees_used")
    wide = wide[[m for m in FAMILY_DEFAULTS if m in wide.columns]].dropna()
    ranks = wide.rank(axis=1).mean().sort_values().rename("mean_rank").to_frame()
    ranks["median_trees_used"] = wide.median()
    fr = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
    head = (f"Friedman over {len(wide)} datasets, {wide.shape[1]} methods: "
            f"chi2 = {fr.statistic:.1f}, p = {fr.pvalue:.2g}")
    pairs = []
    if OWN in wide.columns:
        for other in wide.columns.drop(OWN):
            diff = wide[OWN] - wide[other]
            w = stats.wilcoxon(wide[OWN], wide[other])
            pairs.append({"vs": other, "OWN_cheaper_on": int((diff < 0).sum()),
                          "median_diff": diff.median(), "p": w.pvalue})
    pw = pd.DataFrame(pairs)
    if not pw.empty:
        pw["p_holm"] = holm(pw["p"].to_numpy())
        pw["significant"] = pw["p_holm"] < alpha
    return ranks, pw, head


# ------------------------------------------------------------------------------------------
# 3-4. odniesienia i marginesy
# ------------------------------------------------------------------------------------------
def soft_vs_hard(runs: pd.DataFrame) -> pd.DataFrame:
    """Niezgodność rf_sklearn (miękkie) z full_voting (twarde): naturalny poziom różnic."""
    g = runs[(runs["method"] == "rf_sklearn") & (runs["train_set"] == "train")]
    t = g.groupby(CELL)[["dis", "n"]].sum()
    return (t["dis"] / t["n"]).rename("disagree_soft_vs_hard").to_frame()


def minority_agreement(runs: pd.DataFrame, datasets: Sequence[str]) -> pd.DataFrame:
    g = runs[runs["dataset"].isin(datasets) & runs["method"].isin(FAMILY_DEFAULTS)]
    t = g.groupby(["method", *CELL])[["dis", "n", "dis_min", "n_min"]].sum()
    out = pd.DataFrame({"agree": 1 - t["dis"] / t["n"],
                        "agree_minority": 1 - t["dis_min"] / t["n_min"]})
    return out.unstack(CELL)


def margin_table(mruns: pd.DataFrame) -> pd.DataFrame:
    """Zgodność w przedziałach marginesu (zbiory domyślnego lasu, wszystkie razem; obok
    najgorszy zbiór). Liczebności to próbki, nie niezależne obserwacje: przedział tylko
    opisowo."""
    g = mruns[(mruns["class_weight"] == "none") & mruns["pi"].notna()
              & ~mruns["method"].isin(REFERENCE)]
    pooled = g.groupby(["method", "bin"])[["dis", "n"]].sum()
    agree = (1 - pooled["dis"] / pooled["n"]).unstack("bin")[MARGIN_LABELS]
    per_ds = g.groupby(["method", "bin", "dataset"])[["dis", "n"]].sum()
    per_ds = per_ds[per_ds["n"] >= 50]
    worst = (1 - per_ds["dis"] / per_ds["n"]).groupby(["method", "bin"]).min().unstack("bin")
    agree.columns = [f"agree {c}" for c in agree.columns]
    worst = worst.reindex(columns=MARGIN_LABELS)
    worst.columns = [f"worst {c}" for c in worst.columns]
    share = (g[g["method"] == g["method"].iloc[0]].groupby("bin")["n"].sum()
             .reindex(MARGIN_LABELS))
    out = agree.join(worst)
    out.loc["(share of samples)", agree.columns] = (share / share.sum()).to_numpy()
    return out


# ------------------------------------------------------------------------------------------
def show(title: str, df: pd.DataFrame | str) -> None:
    print(f"\n=== {title} ===")
    print(df if isinstance(df, str) else df.to_string(float_format=lambda x: f"{x:.4f}"))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m analysis.guarantee",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path,
                        default=RESULTS_DIR / "agreement" / "binary.parquet")
    parser.add_argument("--margins", type=Path,
                        default=RESULTS_DIR / "agreement" / "binary_margins.parquet")
    parser.add_argument("--out", type=Path, default=REPORT_DIR / "guarantee")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args(argv)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    margins = load_margins(args.margins) if args.margins.exists() else None
    print(f"results: {args.results}")
    print(f"margins: {args.margins if margins is not None else 'none (file not found)'}")
    runs, mruns, check = collect(args.results, margins)
    if margins is not None:
        print(f"margins joined for {check['joined']} of {check['forests']} forests; "
              f"test_idx mismatches: {check['idx_mismatch']}; samples where the margins file's "
              f"full vote differs from stored full_voting: {check['label_mismatch']}")

    cells = guarantee_cells(runs, args.alpha)
    summary = guarantee_summary(cells, args.alpha)
    show(f"1. Guarantee agree_full >= pi, default forest, alpha = {args.alpha} "
         "(holds_all: H0 agree <= pi rejected on every dataset; not_shown: datasets where it "
         "is not; violations: H0 agree >= pi rejected after Holm)", summary.set_index("method"))
    bad = cells[(cells["class_weight"] == "none") & (cells["p_holds"] >= args.alpha)]
    if not bad.empty:
        show("1b. Cells where the guarantee is not shown", bad.set_index(["method", "dataset"])[
            ["pi", "agree", "lcb", "p_holds", "p_violation_holm", "agree_stopped",
             "stopped_share"]])
    weighted = cells[cells["class_weight"] != "none"]
    if not weighted.empty:
        show("1c. class_weight = balanced forests (not in the IUT)",
             weighted.groupby("method")[["agree", "lcb", "agree_stopped"]].min()
             .rename(columns=lambda c: f"min {c}"))

    ranks, pairs, head = cost_comparison(cells, args.alpha)
    show("2. Cost n_used / T, family defaults at pi = 0.98 (exploratory)", head)
    print(ranks.to_string(float_format=lambda x: f"{x:.4f}"))
    if not pairs.empty:
        print(f"\nWilcoxon signed-rank, {OWN} vs each, Holm:")
        print(pairs.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    failing = summary[~summary["holds_all (IUT)"] & summary["method"].isin(FAMILY_DEFAULTS)]
    if not failing.empty:
        print("note: not shown to keep the guarantee on every dataset: "
              + ", ".join(failing["method"]))

    show("3a. Baseline: soft (rf_sklearn) vs hard (full_voting) disagreement",
         soft_vs_hard(runs))
    show("3b. Agreement on the minority class (family defaults)",
         minority_agreement(runs, ["imbalanced", "rare_event"]))
    if not mruns.empty:
        show("4. Agreement by full-forest vote margin |votes_1 - votes_0| "
             "(default forest; worst = worst dataset with >= 50 samples in the bin)",
             margin_table(mruns))

    args.out.mkdir(parents=True, exist_ok=True)
    cells.to_csv(args.out / "cells.csv", index=False)
    summary.to_csv(args.out / "summary.csv", index=False)
    ranks.to_csv(args.out / "cost_ranks.csv")
    pairs.to_csv(args.out / "cost_wilcoxon.csv", index=False)
    if not mruns.empty:
        margin_table(mruns).to_csv(args.out / "margins.csv")
    print(f"\nCSV files: {args.out}")


if __name__ == "__main__":
    main()
