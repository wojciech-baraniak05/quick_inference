"""Benchmark metod inferencji (pakiet methods) na wytrenowanych lasach; nie zna config.toml.
Zapisuje surowe wyniki do pliku Parquet; metryki i analiza są w analysis/."""
from .benchmark import Benchmark, run_settings
from .data import (DATA_DIR, can_stratify, dataset_path, dropped_columns, find_datasets,
                   load_dataset, make_splits, train_forest, val_split)
from .forest_methods import ForestMethods
from .modes import SUPPORTED_MODES, Mode, check_modes
from .storage import (ARRAY_COLS, INDEX_COLS, PROBA_COLS, PROVENANCE_COLS, ROW_COLS,
                      StoredRuns, code_version, proba_matrix, run_columns, store_runs)
from .suite import BenchmarkSuite

__all__ = ["Benchmark", "BenchmarkSuite", "ForestMethods", "SUPPORTED_MODES", "Mode",
           "check_modes", "DATA_DIR", "can_stratify", "dataset_path", "dropped_columns",
           "find_datasets", "load_dataset", "make_splits", "train_forest", "val_split",
           "ARRAY_COLS", "INDEX_COLS", "PROBA_COLS", "PROVENANCE_COLS", "ROW_COLS",
           "StoredRuns", "code_version", "proba_matrix", "run_columns", "run_settings",
           "store_runs"]
