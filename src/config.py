"""Konfiguracja projektu wczytana z config.toml w katalogu głównym repozytorium albo z pliku
wskazanego zmienną środowiskową QI_CONFIG (np. configs/binary_config_main.toml)."""
import os
import tomllib
from pathlib import Path
from typing import Any

from data_paths import ROOT


def _config_path() -> Path:
    """QI_CONFIG (względem bieżącego katalogu albo katalogu głównego repozytorium), domyślnie
    config.toml w katalogu głównym."""
    value = os.environ.get("QI_CONFIG")
    if not value:
        return ROOT / "config.toml"
    path = Path(value)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"QI_CONFIG: config file not found: {value}")
    return path.resolve()


CONFIG_PATH = _config_path()

with CONFIG_PATH.open("rb") as f:
    _config: dict[str, Any] = tomllib.load(f)

SEED: int = int(_config["seed"])

# [benchmark]
_bench = _config["benchmark"]
TASK: str = _bench.get("task", "classification")    # "classification" | "regression"
DATASETS: list[str] = list(_bench["datasets"])
DROP_COLUMNS: list[str] = list(_bench.get("drop_columns", []))  # kolumny, które nie są cechami
if "out_dir" in _bench:
    raise ValueError('[benchmark] out_dir was replaced by out_file (one Parquet file for all '
                     'runs), e.g. out_file = "results/binary.parquet"')
OUT_FILE: str = _bench["out_file"]                  # plik wyników .parquet, względem data/
MODES: tuple[str, ...] = tuple(_bench["modes"])
# powtórzenia: seed ustala podział danych i las; przy folds >= 2 każdy seed to jedno
# powtórzenie walidacji krzyżowej
SEEDS: list[int] = [int(s) for s in _bench["seeds"]]


def _folds(value: Any) -> int:
    """0 = jeden podział train/test na seed (test_size), K >= 2 = K-fold na seed."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value == 1:
        raise ValueError(f"[benchmark] folds must be 0 (train/test split) or an integer >= 2 "
                         f"(K-fold cross-validation), got {value!r}")
    return value


# podział danych: folds = 0 - jeden podział train/test (test_size) na seed; folds = K >= 2 -
# walidacja krzyżowa: każda próbka trafia do zbioru testowego dokładnie raz na seed, a udział
# testu to 1/K (test_size jest wtedy ignorowane). Klasyfikacja: podziały stratyfikowane
FOLDS: int = _folds(_bench.get("folds", 0))
# udział zbioru testowego w całym zbiorze (przy walidacji krzyżowej 1/K)
TEST_SIZE: float = 1 / FOLDS if FOLDS else float(_bench["test_size"])
if not 0 < TEST_SIZE < 1:
    raise ValueError(f"[benchmark] test_size must be in (0, 1), got {TEST_SIZE}")
# część całego zbioru odkładana z danych uczących na zbiór walidacyjny (metody z calib = "val");
# 0 = bez zbioru walidacyjnego
VAL_SIZE: float = float(_bench.get("val_size", 0.0))
if not 0 <= VAL_SIZE < 1 - TEST_SIZE:
    raise ValueError(f"[benchmark] val_size must be in [0, 1 - test share), got {VAL_SIZE} "
                     f"(test share = {TEST_SIZE:g}" + (f", folds = {FOLDS})" if FOLDS else ")"))
# przy val_size > 0: "separate" (domyślnie) - metody out-of-bag i bez kalibracji dostają las
# uczony na całej części uczącej, a metody z calib = "val" osobny las uczony na niej bez zbioru
# walidacyjnego (uczciwe porównanie OOB z walidacją przy tym samym budżecie danych);
# "shared" - jeden las bez zbioru walidacyjnego dla wszystkich metod
VAL_FORESTS = ("separate", "shared")
VAL_FOREST: str = _bench.get("val_forest", "separate")
if VAL_FOREST not in VAL_FORESTS:
    raise ValueError(f"[benchmark] val_forest must be one of {VAL_FORESTS}, got {VAL_FOREST!r}")
N_ONLINE: int = int(_bench["n_online"])
N_REPEATS: int = int(_bench["n_repeats"])
SKLEARN_SOFT_VOTING: bool = bool(_bench["sklearn_soft_voting"])
# klasyfikacja: rozkład głosów odpytanych drzew w pliku wyników (batch i online), tylko do
# metryk opartych na prawdopodobieństwach; liczony poza pomiarem czasu
SAVE_PROBA: bool = bool(_bench.get("save_proba", True))
# true: metody, których wiersze z tymi samymi ustawieniami przebiegu już są w out_file, nie są
# liczone ponownie (jak python testing.py <config> --resume)
SKIP_EXISTING: bool = bool(_bench.get("skip_existing", False))

# [forest]
FOREST_KEYS = ("n_trees", "max_depth")      # parametry lasu, które można nadpisać per zbiór


def _n_trees(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{where}: n_trees must be a positive integer, got {value!r}")
    return value


def _max_depth(value: Any, where: str) -> int | None:
    """Dodatnia liczba całkowita albo "none" (bez limitu głębokości; TOML nie ma null)."""
    if isinstance(value, str) and value.lower() == "none":
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{where}: max_depth must be a positive integer or "none", '
                         f"got {value!r}")
    return value


_forest = _config["forest"]
N_TREES: int = _n_trees(_forest["n_trees"], "[forest]")
# brak klucza albo "none" = bez limitu głębokości
MAX_DEPTH: int | None = _max_depth(_forest.get("max_depth", "none"), "[forest]")

# [forest.per_dataset.<zbiór>]: nadpisania n_trees / max_depth dla zbioru o tej nazwie pliku
# (bez .parquet); brak klucza = wartość z [forest]
FOREST_PER_DATASET: dict[str, dict[str, Any]] = {}
for _name, _table in _forest.get("per_dataset", {}).items():
    _where = f"[forest.per_dataset.{_name}]"
    if not isinstance(_table, dict):
        raise ValueError(f"{_where}: expected a table of {FOREST_KEYS}, got {_table!r}")
    _unknown = sorted(set(_table) - set(FOREST_KEYS))
    if _unknown:
        raise ValueError(f"{_where}: unknown keys {_unknown}, expected from {FOREST_KEYS}")
    _params: dict[str, Any] = {}
    if "n_trees" in _table:
        _params["n_trees"] = _n_trees(_table["n_trees"], _where)
    if "max_depth" in _table:
        _params["max_depth"] = _max_depth(_table["max_depth"], _where)
    FOREST_PER_DATASET[_name] = _params


def forest_params(dataset: str) -> dict[str, Any]:
    """Parametry lasu dla zbioru: {"n_trees", "max_depth"} z [forest] i jego nadpisań."""
    return {"n_trees": N_TREES, "max_depth": MAX_DEPTH, **FOREST_PER_DATASET.get(dataset, {})}

# [[methods]]: jeden słownik na blok, np. {"type": "ib_pruning", "pi": 0.98}
METHODS: list[dict[str, Any]] = list(_config.get("methods", []))
