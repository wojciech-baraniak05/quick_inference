"""Ustawienia benchmarku z pliku TOML (config.toml albo configs/*.toml), opis kluczy:
docs/Konfiguracja.md."""
import itertools
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast, get_args

from quick_inference.base import Task

from .paths import ROOT
from .modes import Mode, check_modes

ValForest = Literal["separate", "shared"]
VAL_FORESTS: tuple[ValForest, ...] = get_args(ValForest)
# parametry lasu ([forest]), które można nadpisać per zbiór; lista wartości = osobny las
# dla każdej (warianty lasu, np. class_weight = ["none", "balanced"])
FOREST_KEYS = ("n_trees", "max_depth", "class_weight")
# class_weight lasu klasyfikacyjnego; "none" (w Config: None) = bez wag, jak dotąd
CLASS_WEIGHTS = ("none", "balanced", "balanced_subsample")


@dataclass(frozen=True)
class Config:
    path: Path
    seed: int                               # seed generowania zbiorów syntetycznych
    # [benchmark]
    task: Task
    datasets: list[str]                     # pliki albo foldery względem data/
    drop_columns: list[str]                 # kolumny, które nie są cechami
    out_file: str                           # plik wyników .parquet względem data/
    modes: tuple[Mode, ...]
    seeds: list[int]                        # seed ustala podział danych i las
    # 0 = jeden podział train/test na seed; K >= 2 = K-fold na seed (test_size = 1/K)
    folds: int
    test_size: float
    # część CAŁEGO zbioru odkładana z danych uczących na walidację (calib = "val")
    val_size: float
    # przy val_size > 0: "separate" - metody z calib = "val" dostają osobny las uczony bez
    # zbioru walidacyjnego, pozostałe las z całej części uczącej (ten sam budżet danych);
    # "shared" - jeden las bez zbioru walidacyjnego dla wszystkich
    val_forest: ValForest
    n_online: int
    n_repeats: int
    sklearn_soft_voting: bool
    save_proba: bool                        # rozkład głosów w wynikach (tylko do metryk)
    skip_existing: bool                     # jak --resume
    # [forest] i [forest.per_dataset.<zbiór>]; lista = warianty lasu (forest_variants)
    n_trees: int | list[int]
    max_depth: int | None | list[int | None]    # None = bez limitu ("none" w TOML)
    class_weight: str | None | list[str | None]     # None = bez wag ("none" w TOML)
    forest_per_dataset: dict[str, dict[str, Any]]
    # [[methods]]: jeden słownik na blok, np. {"type": "ib_pruning", "pi": 0.98}
    methods: list[dict[str, Any]]

    @property
    def name(self) -> str:
        """Ścieżka configu do kolumny config pliku wyników: względem katalogu głównego."""
        if self.path.is_relative_to(ROOT):
            return self.path.relative_to(ROOT).as_posix()
        return str(self.path)

    def forest_params(self, dataset: str) -> dict[str, Any]:
        """{"n_trees", "max_depth", "class_weight"} dla zbioru: [forest] z jego nadpisaniami;
        wartość może być listą wariantów (forest_variants)."""
        return {"n_trees": self.n_trees, "max_depth": self.max_depth,
                "class_weight": self.class_weight,
                **self.forest_per_dataset.get(dataset, {})}

    def forest_variants(self, dataset: str) -> list[dict[str, Any]]:
        """Lasy jednego podziału zbioru: każda kombinacja wartości z list forest_params, w
        kolejności z configu (np. class_weight = ["none", "balanced"] -> dwa lasy z tym samym
        seedem i podziałem, czyli porównanie w parach)."""
        params = self.forest_params(dataset)
        values = [v if isinstance(v, list) else [v] for v in params.values()]
        return [dict(zip(params, combo)) for combo in itertools.product(*values)]


def config_path(value: str | Path | None = None) -> Path:
    """Ścieżka względem bieżącego katalogu albo katalogu głównego repozytorium; domyślnie
    config.toml w katalogu głównym."""
    if value is None:
        return ROOT / "config.toml"
    path = Path(value)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {value}")
    return path.resolve()


def _folds(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value == 1:
        raise ValueError(f"[benchmark] folds must be 0 (train/test split) or an integer >= 2 "
                         f"(K-fold cross-validation), got {value!r}")
    return value


def _n_trees(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{where}: n_trees must be a positive integer, got {value!r}")
    return value


def _max_depth(value: Any, where: str) -> int | None:
    if isinstance(value, str) and value.lower() == "none":
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{where}: max_depth must be a positive integer or "none", '
                         f"got {value!r}")
    return value


def _class_weight(value: Any, where: str) -> str | None:
    if value not in CLASS_WEIGHTS:
        raise ValueError(f"{where}: class_weight must be one of {CLASS_WEIGHTS}, got {value!r}")
    return None if value == "none" else value


FOREST_PARSERS = {"n_trees": _n_trees, "max_depth": _max_depth, "class_weight": _class_weight}


def _forest_value(key: str, value: Any, where: str) -> Any:
    """Wartość klucza lasu albo lista wariantów (niepusta, bez powtórzeń)."""
    parse = FOREST_PARSERS[key]
    if not isinstance(value, list):
        return parse(value, where)
    parsed = [parse(v, where) for v in value]
    if not parsed or len(set(parsed)) != len(parsed):
        raise ValueError(f"{where}: {key} list must be non-empty without repeats, got {value!r}")
    return parsed


def _per_dataset(tables: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, table in tables.items():
        where = f"[forest.per_dataset.{name}]"
        if not isinstance(table, dict):
            raise ValueError(f"{where}: expected a table of {FOREST_KEYS}, got {table!r}")
        unknown = sorted(set(table) - set(FOREST_KEYS))
        if unknown:
            raise ValueError(f"{where}: unknown keys {unknown}, expected from {FOREST_KEYS}")
        out[name] = {k: _forest_value(k, v, where) for k, v in table.items()}
    return out


def load_config(path: str | Path | None = None) -> Config:
    """Wczytuje i sprawdza plik ustawień (config_path)."""
    path = config_path(path)
    with path.open("rb") as f:
        raw = tomllib.load(f)
    bench, forest = raw["benchmark"], raw["forest"]
    if "out_dir" in bench:
        raise ValueError('[benchmark] out_dir was replaced by out_file (one Parquet file for all '
                         'runs), e.g. out_file = "results/binary.parquet"')

    folds = _folds(bench.get("folds", 0))
    test_size = 1 / folds if folds else float(bench["test_size"])
    if not 0 < test_size < 1:
        raise ValueError(f"[benchmark] test_size must be in (0, 1), got {test_size}")
    val_size = float(bench.get("val_size", 0.0))
    if not 0 <= val_size < 1 - test_size:
        raise ValueError(f"[benchmark] val_size must be in [0, 1 - test share), got {val_size} "
                         f"(test share = {test_size:g}" + (f", folds = {folds})" if folds else ")"))
    task = bench.get("task", "classification")
    class_weights = [forest.get("class_weight", "none"),
                     *(t.get("class_weight", "none") for t in forest.get("per_dataset", {}).values()
                       if isinstance(t, dict))]
    if task == "regression" and any(v != "none" for v in class_weights):
        raise ValueError('[forest] class_weight applies to classification forests only '
                         '(task = "regression")')
    val_forest = bench.get("val_forest", "separate")
    if val_forest not in VAL_FORESTS:
        raise ValueError(f"[benchmark] val_forest must be one of {VAL_FORESTS}, got {val_forest!r}")

    return Config(
        path=path,
        seed=int(raw["seed"]),
        task=task,
        datasets=list(bench["datasets"]),
        drop_columns=list(bench.get("drop_columns", [])),
        out_file=bench["out_file"],
        modes=check_modes(bench["modes"]),
        seeds=[int(s) for s in bench["seeds"]],
        folds=folds,
        test_size=test_size,
        val_size=val_size,
        val_forest=cast(ValForest, val_forest),
        n_online=int(bench["n_online"]),
        n_repeats=int(bench["n_repeats"]),
        sklearn_soft_voting=bool(bench["sklearn_soft_voting"]),
        save_proba=bool(bench.get("save_proba", True)),
        skip_existing=bool(bench.get("skip_existing", False)),
        n_trees=_forest_value("n_trees", forest["n_trees"], "[forest]"),
        max_depth=_forest_value("max_depth", forest.get("max_depth", "none"), "[forest]"),
        class_weight=_forest_value("class_weight", forest.get("class_weight", "none"),
                                   "[forest]"),
        forest_per_dataset=_per_dataset(forest.get("per_dataset", {})),
        methods=list(raw.get("methods", [])),
    )


def config_seed(path: str | Path | None = None) -> int:
    """Sam klucz seed (seed generowania zbiorów syntetycznych) bez sprawdzania reszty pliku."""
    with config_path(path).open("rb") as f:
        return int(tomllib.load(f)["seed"])
