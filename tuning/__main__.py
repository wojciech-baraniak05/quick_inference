"""python -m tuning <config.toml> [--resume]: strojenie wszystkich zbiorów configu, raport CSV
zapisywany po każdym zbiorze (przerwanie nie gubi gotowych wierszy)."""
import argparse
import warnings
from pathlib import Path
from typing import Any

import optuna
import pandas as pd

from benchmark.data import dataset_path, find_datasets

from .config import load_tuning_config
from .search import PARAM_COLUMNS, tune_dataset


def save_row(out: Path, row: dict[str, Any]) -> None:
    """Dopisuje wiersz zbioru do raportu; wiersz tego samego zbioru (dataset_path) zastępuje."""
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    rows = [r for r in rows if r["dataset_path"] != row["dataset_path"]] + [row]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tuning", description=__doc__)
    parser.add_argument("config", help="tuning config, e.g. configs/tuning/binary.toml")
    parser.add_argument("--resume", action="store_true",
                        help="skip datasets already in out_file")
    args = parser.parse_args(argv)
    cfg = load_tuning_config(args.config)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # multivariate / group w TPESampler są oznaczone jako eksperymentalne
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

    done = (set(pd.read_csv(cfg.out_path)["dataset_path"])
            if args.resume and cfg.out_path.exists() else set())
    datasets = find_datasets(cfg.datasets)
    print(f"{len(datasets)} datasets, {cfg.n_trials} trials x {cfg.folds} folds, "
          f"{cfg.n_trees} trees, metric {cfg.metric} -> {cfg.out_path}")
    for path in datasets:
        if dataset_path(path) in done:
            print(f"{path.stem}: in {cfg.out_file}, skipped (--resume)")
            continue
        row = tune_dataset(path, cfg)
        save_row(cfg.out_path, row)
        params = ", ".join(f"{k}={row[k]}" for k in PARAM_COLUMNS if k in row)
        print(f"  best {cfg.metric} = {row['score_mean']:.4f} +- {row['score_std']:.4f} "
              f"(default {row['default_score']:.4f}): {params}", flush=True)


main()
