"""Cała analiza binarna wybranych wariantów (data.METHODS): plik zgodności i plik czasów ->
pliki CSV w data/results/analysis2/binary/.

    python -m analysis2.binary_analysis              (z katalogu głównego repozytorium)
    python -m analysis2.binary_analysis --rebuild    (liczniki od nowa, bez cache/)

Zapisane CSV są w czytelnych jednostkach: odsetki (accuracy, zgodność, WR...) w procentach
z dopiskiem [%], różnice accuracy w punktach procentowych [pp], zaokrąglone do 2 miejsc."""
import argparse
import re
from pathlib import Path

import pandas as pd

from analysis2.binary_analysis import data, tables
from benchmark.paths import RESULTS_DIR

PP = re.compile(r"^(d_acc|d_bal_acc|mean_diff|diff_lo|diff_hi)(_|$)")
PERCENT = re.compile(r"^(acc|bal_acc|agree|dis|wr|worst_agree|share|minority_share)(_|$)")
KEEP_EXACT = {"p", "p_holm", "min_possible_p"}           # p-wartości bez zaokrąglania
# pliki poprzedniej wersji analysis2 (rodziny, widoki A / B / C): usuwane z katalogu wyjściowego
OBSOLETE = ["C_configs.csv", "A_tuned_runs.csv", "T4_fixed_budget.csv", "T5_defaults.csv"]


def readable(table: pd.DataFrame) -> pd.DataFrame:
    """Kolumny odsetków x 100 z dopiskiem [%], różnice x 100 z [pp], reszta liczb do 4 miejsc."""
    out = table.copy()
    for col in table.select_dtypes("number").columns:
        if table[col].dtype == bool or col in KEEP_EXACT:
            continue
        if PP.match(col) or PERCENT.match(col):
            unit = "pp" if PP.match(col) else "%"
            out[col] = (table[col] * 100).round(2)
            out = out.rename(columns={col: f"{col} [{unit}]"})
        elif table[col].dtype.kind == "f":
            out[col] = table[col].round(4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m analysis2.binary_analysis")
    parser.add_argument("--results", type=Path, default=RESULTS_DIR / "agreement" / "binary.parquet")
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "analysis2" / "binary")
    parser.add_argument("--time-results", type=Path,
                        default=RESULTS_DIR / "time" / "binary_real.parquet",
                        help="timing results file (configs/time/binary/real.toml)")
    parser.add_argument("--target", type=float, default=0.98,
                        help="required agreement with the full forest (S4_sensitivity)")
    parser.add_argument("--loss", type=float, default=0.005,
                        help="practical accuracy loss (0.005 = 0.5 pp)")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--rebuild", action="store_true", help="recount, ignore the cache")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    def save(table: pd.DataFrame, name: str) -> None:
        readable(table).to_csv(out / name, index=False, encoding="utf-8-sig")
        print(f"  {name}: {len(table)} rows")

    results = args.results
    ds = data.datasets(results)
    counts = data.counts(results, dict(zip(ds["dataset"], ds["minority_label"])),
                         out / "cache" / "counts.parquet", args.rebuild)
    m = data.run_metrics(counts, ds)

    print("step 0: integrity, T1")
    runs = tables.run_counts(m)
    save(tables.totals(m, runs), "00_totals.csv")
    save(runs, "00_counts.csv")
    sanity = tables.sanity_checks(m)
    save(sanity, "00_sanity.csv")
    for check in sanity.loc[sanity["violations"] > 0, "check"]:
        print(f"  WARNING: sanity check failed: {check}")
    save(tables.datasets_t1(ds, m), "T1_datasets.csv")

    print("T2: methods on every cell (bootstrap CIs take a while)")
    t2 = tables.main_table(m, args.alpha)
    save(t2, "T2_main.csv")

    print("step 3: tests")
    friedman, ranks = tables.rank_tests(t2, args.alpha)
    save(friedman, "T3_friedman.csv")
    save(ranks, "T3_ranks.csv")
    save(tables.wilcoxon_vs_proposed(t2, args.alpha), "T3_wilcoxon.csv")
    within = tables.within_dataset(m, args.alpha)
    save(within, "T3_within_dataset.csv")
    save(tables.win_tie_loss(within), "T3_wtl.csv")

    print("step 4")
    save(tables.sensitivity(t2, args.target, args.loss), "S4_sensitivity.csv")
    save(tables.pi_target(t2), "S4_pi_target.csv")

    print("T6: prediction speed")
    if args.time_results.exists():
        speed = data.speed(args.time_results)
        save(tables.speed_summary(speed), "T6_speed.csv")
        save(tables.speed_per_dataset(speed), "T6_speed_per_dataset.csv")
    else:
        print(f"  WARNING: no timing file {args.time_results}, T6 skipped")
        for name in ["T6_speed.csv", "T6_speed_per_dataset.csv"]:
            (out / name).unlink(missing_ok=True)
    for name in OBSOLETE:
        (out / name).unlink(missing_ok=True)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
