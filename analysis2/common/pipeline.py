"""Przebieg analizy wieloklasowej i regresji: plik wyników -> pliki CSV. Moduł zadania
(multiclass_analysis/data.py, regression_analysis/data.py) daje ustawienia pliku wyników
(RESULTS, TIME_RESULTS, TREES, PI), SETUP oraz funkcje forest_counts, run_metrics i datasets_t1.
Analiza binarna ma własny przebieg (binary_analysis/__main__.py) na tych samych tabelach."""
import argparse
from pathlib import Path
from types import ModuleType

import pandas as pd

from analysis2.common import data as common
from analysis2.common import output, tables
from benchmark.paths import RESULTS_DIR

MIN_RUNS = 10            # przy mniejszej liczbie przebiegów przedziały w obrębie zbioru są bez wartości


def main(task: ModuleType, name: str) -> None:
    parser = argparse.ArgumentParser(prog=f"python -m analysis2.{name}_analysis")
    parser.add_argument("--results", type=Path, default=task.RESULTS)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "analysis2" / name)
    parser.add_argument("--time-results", type=Path, default=task.TIME_RESULTS)
    parser.add_argument("--trees", type=int, default=task.TREES,
                        help="analyse only forests with this number of trees")
    parser.add_argument("--target", type=float, default=task.PI / 100,
                        help="required agreement with the full forest (S4_sensitivity)")
    parser.add_argument("--loss", type=float, default=0.005,
                        help="practical quality loss (0.005 = 0.5 pp)")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--rebuild", action="store_true", help="recount, ignore the cache")
    args = parser.parse_args()
    setup, out = task.SETUP, args.out
    out.mkdir(parents=True, exist_ok=True)

    def save(table: pd.DataFrame, file: str) -> None:
        output.save(table, out / file)

    counts = common.counts(args.results, task.forest_counts,
                           out / "cache" / f"{args.results.stem}.parquet", args.rebuild)
    overview = common.method_overview(counts, setup, args.trees)
    m = task.run_metrics(common.selected(counts, setup, args.trees))

    print(f"step 0: integrity, T1 (forests with {args.trees} trees)")
    save(overview, "00_methods.csv")
    ds = common.dataset_table(args.results, task.generator_columns)
    ds = ds[ds["dataset"].isin(m["dataset"])]
    m = m.merge(ds[["dataset", "type"]], on="dataset")
    runs = tables.run_counts(m)
    save(tables.totals(m, runs, setup), "00_totals.csv")
    save(runs, "00_counts.csv")
    sanity = tables.sanity_checks(m, setup, task.soft_vote(m))
    save(sanity, "00_sanity.csv")
    for check in sanity.loc[sanity["violations"] > 0, "check"]:
        print(f"  WARNING: sanity check failed: {check}")
    save(task.datasets_t1(ds, m), "T1_datasets.csv")
    if runs["n_runs"].min() < MIN_RUNS:
        print(f"  WARNING: only {runs['n_runs'].min()} runs per dataset: confidence intervals "
              f"and within-dataset tests mean nothing yet")

    print("T2: methods on every dataset")
    t2 = tables.main_table(m, setup, args.alpha)
    save(t2, "T2_main.csv")

    print("step 3: tests")
    friedman, ranks = tables.rank_tests(t2, setup, args.alpha)
    save(friedman, "T3_friedman.csv")
    save(ranks, "T3_ranks.csv")
    save(tables.wilcoxon_vs_proposed(t2, setup, args.alpha), "T3_wilcoxon.csv")
    within = tables.within_dataset(m, setup, args.alpha)
    save(within, "T3_within_dataset.csv")
    save(tables.win_tie_loss(within), "T3_wtl.csv")

    print("step 4")
    save(tables.sensitivity(t2, setup, args.target, args.loss), "S4_sensitivity.csv")
    save(tables.pi_target(t2), "S4_pi_target.csv")

    print("T6: prediction speed")
    if args.time_results.exists():
        speed = common.speed(args.time_results, setup, args.trees)
        save(tables.speed_summary(speed, setup), "T6_speed.csv")
        save(tables.speed_per_dataset(speed, setup), "T6_speed_per_dataset.csv")
    else:
        print(f"  WARNING: no timing file {args.time_results}, T6 skipped")
        for file in ["T6_speed.csv", "T6_speed_per_dataset.csv"]:
            (out / file).unlink(missing_ok=True)
    print(f"done: {out}")
