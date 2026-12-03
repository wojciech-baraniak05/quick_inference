"""Raport porównania metod według dokumentu wymagań: metryki jakości (WF-05), kosztu
i wierności (WF-06), kalibracja progów i testy statystyczne (WF-07) oraz tabele zbiorcze
zapisane w katalogu wyników.

Uruchomienie z katalogu głównego repozytorium:
    python -m analysis.report [pliki.parquet ...] [--out DIR] [--alpha 0.05] [--eps 0.01]
                              [--target 0.98] [--val-frac 0.5] [--speed-mode online]
                              [--eq-margin 0.005]
Bez plików: data/results/agreement/{binary,multiclass,regression}.parquet (te, które istnieją).
Pliki czytane są przebieg po przebiegu (evaluation.load_metrics), więc ich rozmiar nie
ogranicza pamięci.
Wynik (domyślnie data/results/report/):
    report.md                    - wszystkie tabele zbiorcze i wyniki testów,
    summary_<grupa>.{csv,md,tex} - tabela zbiorcza metod (binary / multiclass / regression),
    tests_<zadanie>.{csv,md,tex} - tabela zbiorcza testów (classification / regression),
    metrics_runs.csv             - metryki każdego przebiegu (zbiór, seed, fold, scenariusz,
                                   metoda),
    metrics_<grupa>_by_dataset.csv, quality_*.csv, cost_*.csv, overhead.csv,
    mcnemar_*.csv, pi_guarantee_*.csv, tost_*.csv, wilcoxon_control_*.csv,
    wilcoxon_pairs_*.csv, friedman_*.csv, posthoc_control_*.csv, nemenyi_*.csv,
    calibration_*.csv,
    cd_*.png, tradeoff_*.png     - diagramy różnic krytycznych i kompromis szybkość - zgodność.

Protokół (opis: docs/kod/analysis/report.md):
- jakość, zgodność i McNemar w scenariuszu batch (cały zbiór testowy), przyspieszenie
  w scenariuszu --speed-mode (domyślnie online: predykcja pojedynczej próbki, WF-06);
- regresja: predykcja zgodna z pełnym zespołem, gdy błąd względny <= --eps;
- --target: progi metod progowych (rodzina = ta sama metoda dla kilku pi albo k)
  kalibrowane na części walidacyjnej zbioru testowego (--val-frac) do zgodności target,
  testy na pozostałej części; bez --target testy na metodach z pliku wyników;
- w obrębie zbioru (przejście = wszystkie foldy jednego seeda, każda próbka raz): McNemar
  metoda vs pełny zespół (Holm w obrębie metody i powtórzenia), test gwarancji agree >= pi,
  TOST równoważności accuracy / balanced accuracy w ±--eq-margin (poprawka Nadeau-Bengio);
- między zbiorami (zbiór = mediana po przebiegach): Wilcoxon metoda vs pełny zespół (test
  główny, Holm po k - 1), Friedman (F Imana-Davenporta) z post-hoc vs pełny zespół i Nemenyim
  (tylko po odrzuceniu H0 przez Friedmana), Wilcoxon wszystkich par jako dodatek (CSV);
  metryki: przyspieszenie, jakość (balanced accuracy / R^2), zgodność (bez kontroli);
  osobno klasyfikacja i regresja;
- pliki bez powtórzeń pomiaru (n_repeats = 1, configi configs/agreement/): bez metryk czasu
  i testów przyspieszenia (pojedynczy pomiar to szum); kosztem jest odsetek drzew trees_frac;
- warianty lasu (class_weight = "balanced"): testy między zbiorami tylko na wariancie
  domyślnym, porównanie wariantów w osobnej tabeli par (ten sam seed i fold).
"""
import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import evaluation as ev
from analysis import stat_tests as st
from benchmark.paths import REPORT_DIR, RESULTS_DIR

DEFAULT_OUT = REPORT_DIR
# cel zgodności (configs/agreement/<zadanie>/all.toml); brakujące pliki są pomijane
DEFAULT_FILES = [RESULTS_DIR / "agreement" / f"{g}.parquet"
                 for g in ("binary", "multiclass", "regression")]
# metryki czasu: bez powtórzeń pomiaru (n_repeats = 1) raport je pomija
TIME_METRICS = ("time_s", "ms_per_sample", "speedup_vs_full", "speedup_vs_rf")


def is_timed(m: pd.DataFrame) -> bool:
    """Czy czasy w m pochodzą z powtórzonych pomiarów (n_repeats > 1; starsze pliki bez
    kolumny: tak)."""
    return "n_repeats" not in m or not (m["n_repeats"].dropna() <= 1).all()


# --------------------------------------------------------------------------------------
# zapis tabel
# --------------------------------------------------------------------------------------
def _fmt(v: object, digits: int = 4) -> str:
    if v is None or v is pd.NA:
        return "–"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "–"
        if v != 0 and (abs(v) < 10 ** -digits or abs(v) >= 1e6):
            return f"{v:.2e}"
        return f"{v:.{digits}f}"
    return "" if v is None else str(v)


def _flat(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [" ".join(map(str, c)).strip() for c in df.columns]
    if not isinstance(df.index, pd.RangeIndex):
        df = df.reset_index()
    return df


def to_markdown(df: pd.DataFrame, digits: int = 4) -> str:
    df = _flat(df)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(_fmt(v, digits) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def to_latex(df: pd.DataFrame, caption: str, label: str, digits: int = 4) -> str:
    """Tabela booktabs przeskalowana do szerokości strony (pakiety booktabs i graphicx)."""
    df = _flat(df)

    def esc(s: str) -> str:
        for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"),
                     ("#", r"\#"), ("±", r"$\pm$"), ("–", "--")):
            s = s.replace(a, b)
        return s

    cols = "l" + "r" * (len(df.columns) - 1)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
             rf"\caption{{{esc(caption)}}}", rf"\label{{{label}}}",
             r"\resizebox{\textwidth}{!}{%",
             rf"\begin{{tabular}}{{@{{}}{cols}@{{}}}}", r"\toprule",
             " & ".join(rf"\textbf{{{esc(str(c))}}}" for c in df.columns) + r" \\",
             r"\midrule"]
    lines += [" & ".join(esc(_fmt(v, digits)) for v in row) + r" \\"
              for row in df.itertuples(index=False)]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)


class Report:
    """Zbiera tabele: każda trafia do CSV, a jej wersja Markdown do report.md."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.out.mkdir(parents=True, exist_ok=True)
        self.parts: list[str] = []

    def text(self, s: str) -> None:
        self.parts.append(s)
        print(s)

    def table(self, name: str, df: pd.DataFrame, title: str, digits: int = 4,
              md: pd.DataFrame | None = None, latex: str | None = None) -> None:
        """name.csv z df; do raportu md (domyślnie df); latex = podpis -> też name.tex."""
        df.to_csv(self.out / f"{name}.csv", index=not isinstance(df.index, pd.RangeIndex))
        shown = df if md is None else md
        block = f"\n### {title}\n\n`{name}.csv`\n\n" + to_markdown(shown, digits)
        self.parts.append(block)
        print(f"\n=== {title} ({name}.csv) ===")
        with pd.option_context("display.width", 250, "display.max_columns", None,
                               "display.max_rows", 60, "display.float_format", "{:.4f}".format):
            print(_flat(shown).to_string(index=False))
        if latex:
            (self.out / f"{name}.md").write_text(to_markdown(shown, digits) + "\n",
                                                 encoding="utf-8")
            (self.out / f"{name}.tex").write_text(
                to_latex(shown, latex, f"tab:{name}", digits) + "\n", encoding="utf-8")

    def save(self) -> Path:
        path = self.out / "report.md"
        path.write_text("\n".join(self.parts) + "\n", encoding="utf-8")
        return path


# --------------------------------------------------------------------------------------
# wykresy
# --------------------------------------------------------------------------------------
def _plt():
    import matplotlib
    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def cd_diagram(mean_ranks: pd.Series, cd: float, title: str, path: Path) -> None:
    """Diagram różnic krytycznych: średnie rangi (1 = najlepsza); grube kreski łączą
    metody, których rangi różnią się o mniej niż CD (nierozróżnialne testem Nemenyiego)."""
    plt = _plt()
    r = mean_ranks.sort_values()
    k = len(r)
    half = (k + 1) // 2
    vals = r.to_numpy()
    # grupy: maksymalne ciągi metod (wg rangi) o rozpiętości < CD
    groups, last_end = [], -1
    for i in range(k):
        j = i
        while j + 1 < k and vals[j + 1] - vals[i] < cd:
            j += 1
        if j > i and j > last_end:
            groups.append((i, j))
            last_end = j
    top = -0.5 - 0.18 * len(groups)                 # etykiety pod kreskami grup
    fig, ax = plt.subplots(figsize=(10, 1.6 + 0.42 * (half - top)))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(top - half - 0.3, 2.2)
    ax.axhline(0, color="0.3", lw=1)
    for x in range(1, k + 1):
        ax.plot([x, x], [0, 0.15], color="0.3", lw=1)
        ax.text(x, 0.35, str(x), ha="center", fontsize=9)
    ax.plot([1, 1 + cd], [1.4, 1.4], color="0.1", lw=2)
    ax.text(1 + cd / 2, 1.65, f"CD = {cd:.2f}", ha="center", fontsize=9)
    for i, (name, rank) in enumerate(r.items()):
        y = top - (i % half) - 0.4
        left = i < half
        x_text = 0.55 if left else k + 0.45
        ax.plot([rank, rank, x_text], [0, y, y], color="0.45", lw=0.8)
        ax.text(x_text, y + 0.12, f"{name} ({rank:.2f})", fontsize=8.5,
                ha="left" if left else "right", va="bottom")
    for g, (i, j) in enumerate(groups):
        y = -0.35 - 0.18 * g
        ax.plot([vals[i] - 0.03, vals[j] + 0.03], [y, y], color="0.1", lw=3)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def tradeoff_plot(summary: pd.DataFrame, speed_col: str, title: str, path: Path) -> None:
    """Mediany przyspieszenia i zgodności metod (krzywa przyspieszenie - zgodność)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 6))
    s = summary.dropna(subset=[speed_col, "agree_full"])
    ax.scatter(s[speed_col], s["agree_full"], s=30)
    for name, r in s.iterrows():
        ax.annotate(str(name), (r[speed_col], r["agree_full"]), xytext=(4, 2),
                    textcoords="offset points", fontsize=7)
    ax.set_xscale("log")
    ax.axvline(1, color="0.5", lw=1)
    ax.set_xlabel(f"{speed_col} (median over runs, log)")
    ax.set_ylabel("agree_full (median over runs)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# części raportu
# --------------------------------------------------------------------------------------
def med_iqr(m: pd.DataFrame, col: str, by: str = "method") -> pd.Series:
    g = m.groupby(by, sort=False)[col]
    med, q = g.median(), g.agg(ev.iqr)
    return pd.Series([f"{a:.4g} [{b:.2g}]" if pd.notna(a) else "–" for a, b in zip(med, q)],
                     index=med.index)


def descriptive(rep: Report, m: pd.DataFrame, group: str, speed_mode: str,
                plots: bool) -> None:
    """WF-05 i WF-06 dla jednej grupy zbiorów: jakość, koszt, zgodność, tabela zbiorcza."""
    task = "regression" if group == "regression" else "classification"
    order = ev.method_order(m)
    batch = m[m["mode"] == "batch"]
    n_ds, seeds = m["ds"].nunique(), sorted(m["seed"].unique().tolist())
    n_folds = m["fold"].nunique() if "fold" in m else 1
    folds = f", {n_folds} folds per seed" if n_folds > 1 else ""
    rep.text(f"\n## {group}: {n_ds} datasets, seeds {seeds}{folds}, "
             f"{m['method'].nunique()} methods")
    timed = is_timed(m)
    if not timed:
        rep.text("\nTimes are single measurements (n_repeats = 1): time and speedup metrics "
                 "are left out, cost is the share of trees queried (trees_frac).")

    quality = ev.QUALITY[task]
    q = ev.spread(batch, quality, ["method"]).reindex(order)
    rep.table(f"quality_{group}", q,
              f"{group}: quality (batch), median / IQR / std / min / max over runs",
              md=pd.DataFrame({c: med_iqr(batch, c) for c in quality}).reindex(order))

    cost_cols = [c for c in [*ev.COST, *ev.AGREE] if c in m.columns
                 and (timed or c not in TIME_METRICS)]
    for mode in m["mode"].unique():
        mm = m[m["mode"] == mode]
        c = ev.spread(mm, cost_cols, ["method"]).reindex(order)
        rep.table(f"cost_{group}_{mode}", c,
                  f"{group}: cost and agreement ({mode}), median / IQR / std / min / max "
                  f"over runs",
                  md=pd.DataFrame({k: med_iqr(mm, k) for k in cost_cols
                                   if mm[k].notna().any()}).reindex(order))

    # per zbiór: mediana i IQR po przebiegach (seedy x foldy) każdej metryki
    cols = [c for c in [*quality, *cost_cols] if c in m.columns]
    by_ds = ev.spread(m, cols, ["mode", "ds", "method"])
    by_ds.to_csv(rep.out / f"metrics_{group}_by_dataset.csv")
    rep.text(f"\nper dataset (median / IQR / std over runs, every metric and mode): "
             f"`metrics_{group}_by_dataset.csv`")
    key = quality[1] if task == "classification" else "r2"
    cost_value = ("speedup_vs_full", speed_mode) if timed else ("trees_frac", "batch")
    for value, mode in ((key, "batch"), ("agree_full", "batch"), cost_value):
        mm = m[m["mode"] == mode]
        if value in mm and mm[value].notna().any():
            rep.table(f"by_dataset_{group}_{value}_{mode}", ev.per_dataset(mm, value).T,
                      f"{group}: {value} ({mode}), median over runs (rows: methods)",
                      digits=3)

    # tabela zbiorcza metod
    speed = m[m["mode"] == speed_mode]
    summ = pd.DataFrame(index=pd.Index(order, name="method"))
    summ["runs"] = batch.groupby("method").size()
    for c in quality:
        summ[c] = batch.groupby("method")[c].median()
    summ["agree_full"] = batch.groupby("method")["agree_full"].median()
    summ["agree_full_min"] = batch.groupby("method")["agree_full"].min()
    if "agree_delta" in batch and batch["agree_delta"].notna().any():
        summ["agree_delta"] = batch.groupby("method")["agree_delta"].median()
    summ["trees_mean"] = batch.groupby("method")["trees_mean"].median()
    summ["trees_frac"] = batch.groupby("method")["trees_frac"].median()
    if timed:
        summ[f"ms_per_sample_{speed_mode}"] = speed.groupby("method")["ms_per_sample"].median()
        summ[f"ms_iqr_{speed_mode}"] = speed.groupby("method")["ms_per_sample"].agg(ev.iqr)
        for mode in m["mode"].unique():
            mm = m[m["mode"] == mode]
            summ[f"speedup_vs_full_{mode}"] = mm.groupby("method")["speedup_vs_full"].median()
            if "speedup_vs_rf" in mm and mm["speedup_vs_rf"].notna().any():
                summ[f"speedup_vs_rf_{mode}"] = mm.groupby("method")["speedup_vs_rf"].median()
        col, what = f"speedup_vs_full_{speed_mode}", f"speedup ({speed_mode})"
    else:
        # przyspieszenie w liczbie odpytanych drzew: T / średnia liczba drzew
        summ["tree_speedup"] = 1 / summ["trees_frac"]
        col, what = "tree_speedup", "tree speedup (1 / trees_frac)"
    rep.table(f"summary_{group}", summ,
              f"{group}: summary per method (medians over runs; quality, agreement and trees "
              f"in batch" + (f", ms per sample in {speed_mode})" if timed else ")"),
              latex=f"{group}: metryki metod (mediany po przebiegach)")
    if plots:
        tradeoff_plot(summ.drop(index=[x for x in ev.REFS if x in summ.index]), col,
                      f"{group}: {what} vs agreement (batch)",
                      rep.out / f"tradeoff_{group}.png")
        rep.text(f"\n![tradeoff {group}](tradeoff_{group}.png)")


def calibration_table(cal: pd.DataFrame) -> pd.DataFrame:
    """Wynik kalibracji: dla każdej rodziny udział przebiegów, w których osiągnięto target,
    i wybierane progi (metoda: liczba przebiegów)."""
    c = cal[(cal["mode"] == "batch") & ~cal["calib_status"].isin(["reference", "no threshold"])]
    rows = []
    for name, g in c.groupby("method", sort=False):
        picks = g["calib_member"].value_counts()
        rows.append({"family": name, "runs": len(g),
                     "reached": float((g["calib_status"] == "reached").mean()),
                     "val_agree_median": g["calib_val_agree"].median(),
                     "chosen": ", ".join(f"{k}: {v}" for k, v in picks.items())})
    return pd.DataFrame(rows)


def test_metrics(tg: str, timed: bool = True) -> list[tuple[str, str, bool, bool, bool]]:
    """Metryki testów między zbiorami: (kolumna, scenariusz: "speed" = --speed-mode,
    większa = lepsza, porównanie logarytmów, czy kontrola wchodzi do testów). Zgodność
    z pełnym zespołem kontroli zawsze wynosi 1, więc porównuje się tylko metody między sobą.
    Bez powtórzeń pomiaru (timed = False) kosztem jest trees_frac (kontrola: zawsze 1)."""
    quality = "balanced_accuracy" if tg == "classification" else "r2"
    cost = (("speedup_vs_full", "speed", True, True, True) if timed
            else ("trees_frac", "batch", False, True, False))
    return [cost,
            (quality, "batch", True, False, True),
            ("agree_full", "batch", True, False, False)]


def _verdict(better: pd.Series, control: str) -> pd.Series:
    """Kolumna better testu vs kontrola jako better / worse / n.s. z perspektywy metody."""
    return pd.Series(np.where(better == "", "n.s.",
                              np.where(better == control, "worse", "better")),
                     index=better.index)


def statistics(rep: Report, m: pd.DataFrame, tg: str, alpha: float, speed_mode: str,
               plots: bool, note: str, eq_margin: float = 0.005) -> None:
    """WF-07 dla klasyfikacji albo regresji (opis testów: stat_tests.py). W obrębie zbioru:
    McNemar i test gwarancji pi na przejściach (wszystkie foldy jednego seeda, każda próbka
    raz), TOST z poprawką Nadeau-Bengio. Między zbiorami: Wilcoxon vs kontrola (test główny),
    Friedman z post-hoc vs kontrola i Nemenyim; Wilcoxon wszystkich par tylko w CSV."""
    ref = ev.full_ref(tg)
    batch = m[m["mode"] == "batch"]
    order = ev.method_order(m)
    n_ds = batch["ds"].nunique()
    n_seeds = batch["seed"].nunique()
    n_folds = batch["fold"].nunique() if "fold" in batch else 1
    split = (f"{n_folds}-fold cross-validation x {n_seeds} repetitions" if n_folds > 1
             else f"one train/test split per seed, {n_seeds} seeds")
    rep.text(f"\n## Statistical tests: {tg} ({note}, alpha = {alpha})")
    rep.text(f"\n{n_ds} datasets, {split}. Within a dataset the unit is a test sample, "
             f"counted once per pass (all folds of one seed). Between datasets the unit is a "
             f"dataset (median over runs); main tests compare every method with {ref} "
             f"(Holm over k - 1); post-hoc tests reject only when Friedman (Iman-Davenport F) "
             f"rejects.")
    summary = pd.DataFrame(index=pd.Index(order, name="method"))

    # ---- w obrębie zbioru
    if tg == "classification" and "b" in batch:
        mc = st.mcnemar_table(batch, ref, alpha)
        rep.table(f"mcnemar_{tg}", mc,
                  f"McNemar: method vs {ref} per dataset and repetition (b: only method "
                  f"right, c: only {ref} right; summed over folds, every sample once; exact p, "
                  f"Holm per method and repetition); shown: H0 rejected",
                  md=mc[mc["reject_H0"]])
        ms = st.mcnemar_summary(mc)
        summary["mcnemar_reject_all"] = (ms["reject_all"].astype(int).astype(str) + "/"
                                         + ms["datasets"].astype(str))
        summary["mcnemar_full_better_all"] = ms["full_better_all"].astype("Int64")

    passes, pi_tab = st.pi_guarantee_table(batch, alpha)
    if not pi_tab.empty:
        passes.to_csv(rep.out / f"pi_guarantee_{tg}_passes.csv", index=False)
        what = ("|y - y_full| <= delta" if tg == "regression"
                else "the same class as the full ensemble")
        rep.table(f"pi_guarantee_{tg}", pi_tab,
                  f"Guarantee agreement >= pi ({what}): exact one-sided binomial test per "
                  f"pass (dataset x repetition), Holm per method; ci: Clopper-Pearson "
                  f"{1 - alpha:g} pooled over datasets per repetition (lowest / highest bound); "
                  f"passes: `pi_guarantee_{tg}_passes.csv`")
        summary["pi_violations"] = (pi_tab["violations"].astype(str) + "/"
                                    + pi_tab["passes"].astype(str))

    if tg == "classification":
        parts = []
        for metric in ("accuracy", "balanced_accuracy"):
            if metric not in batch:
                continue
            per_ds, overall = st.tost_table(batch, ref, metric, eq_margin, alpha)
            if overall.empty:
                continue
            per_ds.to_csv(rep.out / f"tost_{tg}_{metric}_by_dataset.csv", index=False)
            parts.append(overall)
            o = overall.set_index("method")
            summary[f"tost_{metric}"] = o["verdict"]
            summary[f"tost_{metric}_equiv_ds"] = o["datasets_equiv"].astype(str) + f"/{n_ds}"
        if parts:
            rep.table(f"tost_{tg}", pd.concat(parts, ignore_index=True),
                      f"TOST: equivalence with {ref} within +-{eq_margin * 100:g} pp over "
                      f"datasets (pairs = datasets, mean difference per dataset; CI "
                      f"{1 - 2 * alpha:g}); datasets_equiv: datasets where the per-dataset "
                      f"TOST (pairs = runs, Nadeau-Bengio corrected variance, "
                      f"`tost_{tg}_<metric>_by_dataset.csv`) says equivalent")

    # ---- między zbiorami
    fr_rows, nem_parts, post_parts, wil_parts, ctl_parts = [], [], [], [], []
    for col, mode, higher, log, with_control in test_metrics(tg, is_timed(m)):
        mode = speed_mode if mode == "speed" else mode
        mm = m[m["mode"] == mode]
        if mm.empty or col not in mm or mm[col].isna().all():
            continue
        piv = ev.per_dataset(mm, col)
        if not with_control:
            piv = piv.drop(columns=[ref], errors="ignore")
        label = f"{col} ({mode})"
        missing = piv.columns[piv.isna().any()].tolist()
        full_piv = piv.drop(columns=missing)
        if missing:
            rep.text(f"\n{label}: methods without results on every dataset, left out of "
                     f"Friedman: {', '.join(missing)}")

        if with_control and ref in piv:
            wc = st.wilcoxon_vs_control(piv, ref, alpha, higher_better=higher, log=log)
            wc.insert(0, "metric", label)
            ctl_parts.append(wc)
            summary[f"vs_{ref} {label}"] = _verdict(wc.set_index("method")["better"], ref)
            warn = st.power_note(int(wc["n_datasets"].max()) if len(wc) else 0, len(wc), alpha)
            if warn:
                rep.text(f"\n**{label}:** {warn}")
        w = st.wilcoxon_pairs(piv, alpha, higher_better=higher, log=log)
        w.insert(0, "metric", label)
        wil_parts.append(w)

        if full_piv.shape[0] >= 2 and full_piv.shape[1] >= 3:
            control = ref if with_control else None
            res, ranks, nem, post = st.friedman_nemenyi(full_piv, alpha, higher_better=higher,
                                                        control=control)
            fr_rows.append({"metric": label, **res})
            nem.insert(0, "metric", label)
            nem_parts.append(nem)
            if post is not None:
                post.insert(0, "metric", label)
                post_parts.append(post)
            summary[f"mean_rank {label}"] = ranks
            if plots:
                path = rep.out / f"cd_{tg}_{col}_{mode}.png"
                cd_diagram(ranks, res["cd"], f"{tg}: {label}, mean ranks (Nemenyi, "
                           f"alpha={alpha}, N={res['N']})", path)
                rep.text(f"\n![CD {label}]({path.name})")
        else:
            rep.text(f"\n{label}: Friedman needs >= 2 datasets and >= 3 methods "
                     f"(have {full_piv.shape[0]} x {full_piv.shape[1]}), skipped")

    if ctl_parts:
        ctl = pd.concat(ctl_parts, ignore_index=True)
        rep.table(f"wilcoxon_control_{tg}", ctl,
                  f"Main test: Wilcoxon signed-rank, every method vs {ref} over datasets "
                  f"(Holm over k - 1 per metric; speedup compared as log ratio, effect = "
                  f"median method / control)")
    if fr_rows:
        rep.table(f"friedman_{tg}", pd.DataFrame(fr_rows),
                  "Friedman over datasets (blocks: datasets, median over runs): chi^2 and "
                  "Iman-Davenport F (decision); cd = Nemenyi critical difference")
    if post_parts:
        post = pd.concat(post_parts, ignore_index=True)
        rep.table(f"posthoc_control_{tg}", post,
                  f"Post-hoc after Friedman, mean ranks vs {ref} (z test, Holm over k - 1; "
                  f"rejects only when Friedman rejects)")
    if nem_parts:
        nem = pd.concat(nem_parts, ignore_index=True)
        rep.table(f"nemenyi_{tg}", nem,
                  "Nemenyi post-hoc, all method pairs (p adjusted by the test itself; rejects "
                  "only when Friedman rejects); shown: H0 rejected",
                  md=nem[nem["reject_H0"]])
    if wil_parts:
        wil = pd.concat(wil_parts, ignore_index=True)
        wil.to_csv(rep.out / f"wilcoxon_pairs_{tg}.csv", index=False)
        rep.text(f"\nWilcoxon for all method pairs (secondary, Holm over all pairs): "
                 f"`wilcoxon_pairs_{tg}.csv`")
    rep.table(f"tests_{tg}", summary,
              f"{tg}: test summary per method (McNemar: datasets rejected in every "
              f"repetition; pi violations / passes; TOST verdict; vs {ref}: Wilcoxon vs "
              f"control; Friedman mean ranks, 1 = best)",
              digits=2, latex=f"{tg}: podsumowanie testów statystycznych")


def main(paths: Sequence[str | Path], out: Path = DEFAULT_OUT, alpha: float = 0.05,
         eps: float = 0.01, atol: float = 0.0, target: float | None = None,
         val_frac: float = 0.5, speed_mode: str = "online", plots: bool = True,
         eq_margin: float = 0.005) -> Report:
    paths = [Path(p) for p in paths]
    res = ev.load_metrics(paths, eps, atol, target, val_frac)
    m = res.m
    if speed_mode not in set(m["mode"]):
        speed_mode = "batch"
    rep = Report(Path(out))
    rep.text("# Method comparison report\n")
    rep.text("Files: " + ", ".join(f"`{p.name}`" for p in paths)
             + f"  \nalpha = {alpha}, regression agreement: relative error <= {eps}"
             + (f" (+ atol {atol})" if atol else "")
             + f", speed mode: {speed_mode}, threshold calibration: "
             + (f"target agreement {target}, validation part {val_frac} of the test set"
                if target is not None else "none (tests on the methods from the file)")
             + f", TOST margin: +-{eq_margin * 100:g} pp")
    if is_timed(m):
        rep.text("\nTime spread: the results file stores the median of n_repeats measurements "
                 "per run, so the spread of time (IQR, std) is over runs (seeds x folds).")
    ap = m[m["group"] != "regression"]
    if not ap.empty:
        n_votes = int((ap["ap_source"] == "votes").sum())
        rep.text(f"Average precision: from the vote distribution of the queried trees in "
                 f"{n_votes} of {len(ap)} classification rows (y_proba, computed outside the timed "
                 f"run), from hard predictions in the rest.")

    m.to_csv(rep.out / "metrics_runs.csv", index=False)
    for group in ev.GROUPS:
        if (m["group"] == group).any():
            descriptive(rep, m[m["group"] == group], group, speed_mode, plots)

    timed_groups = [g for g, mg in m.groupby("group") if is_timed(mg)]
    ov = ev.overhead(m[m["group"].isin(timed_groups)])
    if not ov.empty:
        rep.table("overhead", ov, "NF-03: time of the full ensemble (own implementation) / "
                  "rf.predict (n_jobs=1), per run; target <= 1.2 in single-sample (online) mode")

    variant_table(rep, m)
    for tg, groups in ev.TEST_GROUPS.items():
        if not m["group"].isin(groups).any():
            continue
        if target is not None:
            cal = res.cal[res.cal["group"].isin(groups)]
            mt = res.m_cal[res.m_cal["group"].isin(groups)]
            rep.table(f"calibration_{tg}", calibration_table(cal),
                      f"{tg}: threshold calibration to agreement >= {target} on the "
                      f"validation part (share of runs where reached, chosen thresholds)")
            note = f"calibrated to agreement {target}, evaluation part of the test set"
        else:
            mt = m[m["group"].isin(groups)]
            note = "methods as in the results file"
        default = ev.default_variant(mt)
        if not default.all():
            note += "; forest variants (e.g. class_weight) left out, see the variants table"
        statistics(rep, mt[default], tg, alpha, speed_mode, plots, note, eq_margin)

    path = rep.save()
    print(f"\nreport: {path}")
    return rep


VARIANT_METRICS = ("balanced_accuracy", "r2", "agree_full", "agree_full_minclass", "trees_frac")


def variant_table(rep: Report, m: pd.DataFrame) -> None:
    """Warianty lasu (ev.VARIANT_COLS, np. class_weight = "balanced") wobec lasu domyślnego
    tego samego zbioru: różnica wariant - domyślny w parach przebiegów (ten sam seed, fold,
    las i metoda, scenariusz batch). Mediana i IQR różnic, udział par z różnicą > 0."""
    batch = m[m["mode"] == "batch"]
    for c in ev.VARIANT_COLS:
        if c not in batch or batch[c].isna().all():
            continue
        key = ["dataset", "seed", "fold", "train_set", "method"]
        metrics = [x for x in VARIANT_METRICS if x in batch and batch[x].notna().any()]
        base = batch[batch[c].isna()].set_index(key)[metrics]
        rows = []
        for (value, group), g in batch[batch[c].notna()].groupby([c, "group"], sort=False):
            d = g.set_index(key)[metrics] - base.reindex(g.set_index(key).index)
            d = d.dropna(how="all").reset_index()
            for (ds, method), h in d.groupby(["dataset", "method"], sort=False):
                row = {"group": group, "dataset": ds, c: value, "method": method,
                       "pairs": len(h)}
                for x in metrics:
                    row[f"{x}_diff_median"] = h[x].median()
                    row[f"{x}_diff_iqr"] = ev.iqr(h[x])
                    row[f"{x}_share_up"] = float((h[x] > 0).mean())
                rows.append(row)
        if rows:
            rep.table(f"{c}_variants", pd.DataFrame(rows),
                      f"Forest variant {c} vs default forest of the same dataset: difference "
                      f"variant - default over paired runs (same seed, fold and method, batch); "
                      f"share_up: share of pairs with a positive difference")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("files", nargs="*", help="results files (.parquet)")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    p.add_argument("--alpha", type=float, default=0.05, help="significance level")
    p.add_argument("--eps", type=float, default=0.01,
                   help="regression: max relative error vs the full ensemble for agreement")
    p.add_argument("--atol", type=float, default=0.0,
                   help="regression: absolute tolerance added to eps * |y_full|")
    p.add_argument("--target", type=float, default=None,
                   help="calibrate thresholds to this agreement before the tests")
    p.add_argument("--val-frac", type=float, default=0.5,
                   help="part of the test set used for threshold calibration")
    p.add_argument("--speed-mode", default="online", choices=["online", "batch"],
                   help="mode for speedup and time per sample")
    p.add_argument("--eq-margin", type=float, default=0.005,
                   help="TOST equivalence margin for accuracy differences (0.005 = 0.5 pp)")
    p.add_argument("--no-plots", action="store_true", help="skip PNG figures")
    a = p.parse_args(argv)
    if not a.eq_margin > 0:
        p.error("--eq-margin must be > 0")
    if not 0 < a.alpha < 1:
        p.error("--alpha must be in (0, 1)")
    if a.target is not None and not 0 < a.target <= 1:
        p.error("--target must be in (0, 1]")
    return a


if __name__ == "__main__":
    args = parse_args()
    files = args.files or [f for f in DEFAULT_FILES if f.exists()]
    if not files:
        raise SystemExit("no results files given and none of "
                         + ", ".join(f.name for f in DEFAULT_FILES) + " exists")
    main(files, args.out, args.alpha, args.eps, args.atol, args.target, args.val_frac,
         args.speed_mode, not args.no_plots, args.eq_margin)
