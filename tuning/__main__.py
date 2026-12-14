"""python -m tuning <config.toml>: strojenie wszystkich zbiorów configu, raport CSV zapisywany
po każdym zbiorze (przerwanie nie gubi gotowych wierszy). Wznawianie nie potrzebuje flagi:
triale są w bazie SQLite, a zbiór z kompletem triali tylko odtwarza swój wiersz."""
import argparse
import warnings
from pathlib import Path
from typing import Any

import optuna
import pandas as pd

from benchmark.data import find_datasets

from .config import load_tuning_config
from .search import tune_dataset


def save_row(out: Path, row: dict[str, Any]) -> None:
    """Dopisuje wiersz zbioru do raportu; wiersz tego samego zbioru (dataset_path) zastępuje."""
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    rows = [r for r in rows if r["dataset_path"] != row["dataset_path"]] + [row]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m tuning", description=__doc__)
    parser.add_argument("config", help="tuning config, e.g. configs/tuning/binary.toml")
    args = parser.parse_args(argv)
    cfg = load_tuning_config(args.config)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    # multivariate / group w TPESampler są oznaczone jako eksperymentalne
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)

    datasets = find_datasets(cfg.datasets)
    print(f"{len(datasets)} datasets, {cfg.n_trials} trials x {cfg.folds} folds, "
          f"{cfg.n_trees} trees, metric {cfg.metric} -> {cfg.out_path}")
    for path in datasets:
        save_row(cfg.out_path, tune_dataset(path, cfg))


main()
