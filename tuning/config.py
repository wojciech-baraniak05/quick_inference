"""Ustawienia strojenia z pliku TOML (configs/tuning/*.toml), opis kluczy: docs/Konfiguracja.md."""
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, cast, get_args

from quick_inference.params import check_choice
from quick_inference.types import Task

from benchmark.config import config_path
from benchmark.paths import DATA_DIR

# nazwy scorerów sklearn (sklearn.metrics.get_scorer): F1 klasy 1 (binarne), macro-F1
# (wieloklasowe), R² (regresja)
Metric = Literal["f1", "f1_macro", "r2"]
METRICS: tuple[Metric, ...] = get_args(Metric)
# zadanie wynika z metryki, więc config go nie podaje
METRIC_TASK: dict[Metric, Task] = {"f1": "classification", "f1_macro": "classification",
                                   "r2": "regression"}


@dataclass(frozen=True)
class TuningConfig:
    path: Path
    seed: int                   # seed przycięcia zbioru, foldów, próbnika TPE i lasu
    datasets: list[str]         # pliki albo foldery względem data/
    drop_columns: list[str]     # kolumny, które nie są cechami
    out_file: str               # raport .csv względem data/
    metric: Metric
    n_trees: int
    folds: int                  # foldy wewnętrznej walidacji krzyżowej jednego trialu
    n_trials: int               # zakończone triale (ukończone + ucięte) na zbiór
    max_rows: int               # większe zbiory są przycinane na czas strojenia

    @property
    def task(self) -> Task:
        return METRIC_TASK[self.metric]

    @property
    def out_path(self) -> Path:
        return DATA_DIR / self.out_file

    @property
    def storage_path(self) -> Path:
        """Baza Optuny (SQLite) obok raportu: historia triali, z niej wznawiane jest strojenie."""
        return self.out_path.with_suffix(".db")

    def identity(self) -> dict[str, Any]:
        """Ustawienia, od których zależy wynik triala; zapisane w study, bo wznowienie z innymi
        ustawieniami mieszałoby niezgodne triale."""
        keys = ("seed", "metric", "n_trees", "folds", "max_rows", "drop_columns")
        return {k: v for k, v in asdict(self).items() if k in keys}


def _int_at_least(value: Any, key: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"[tuning] {key} must be an integer >= {minimum}, got {value!r}")
    return value


def load_tuning_config(path: str | Path) -> TuningConfig:
    """Wczytuje i sprawdza plik ustawień strojenia (ścieżka jak benchmark.config.config_path)."""
    path = config_path(path)
    with path.open("rb") as f:
        raw = tomllib.load(f)
    tuning = raw["tuning"]
    metric = tuning["metric"]
    check_choice("[tuning]", "metric", metric, METRICS)
    out_file = tuning["out_file"]
    if not out_file.endswith(".csv"):
        raise ValueError(f"[tuning] out_file must be a .csv file, got {out_file!r}")
    return TuningConfig(
        path=path,
        seed=_int_at_least(raw["seed"], "seed", 0),
        datasets=list(tuning["datasets"]),
        drop_columns=list(tuning.get("drop_columns", [])),
        out_file=out_file,
        metric=cast(Metric, metric),
        n_trees=_int_at_least(tuning["n_trees"], "n_trees"),
        folds=_int_at_least(tuning.get("folds", 3), "folds", 2),
        n_trials=_int_at_least(tuning["n_trials"], "n_trials"),
        max_rows=_int_at_least(tuning["max_rows"], "max_rows"),
    )
