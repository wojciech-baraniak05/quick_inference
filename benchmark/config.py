"""Ustawienia benchmarku z pliku TOML (config.toml albo configs/*.toml), opis kluczy:
docs/Konfiguracja.md."""
import itertools
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast, get_args

from quick_inference.params import check_choice
from quick_inference.types import Task

from .data import BAG_MAX_FEATURES, TASKS, base_estimator
from .modes import Mode, check_modes
from .paths import ROOT

ValForest = Literal["separate", "shared"]
VAL_FORESTS: tuple[ValForest, ...] = get_args(ValForest)
# parametry lasu ([forest]), które można nadpisać per zbiór; lista wartości = osobny las
# dla każdej (warianty lasu, np. class_weight = ["none", "balanced"]). model: "rf" (w Config:
# None) = las losowy, inaczej bagging modeli ("bagging_lr", ...; data.BAGGING_MODEL), wtedy
# n_trees to liczba członków, a bag_max_features udział cech każdego członka
FOREST_KEYS = ("n_trees", "max_depth", "class_weight", "model", "bag_max_features")
# class_weight lasu klasyfikacyjnego albo (tylko "none" / "balanced") członka baggingu modeli
# liniowych; "none" (w Config: None) = bez wag, jak dotąd
CLASS_WEIGHTS = ("none", "balanced", "balanced_subsample")


@dataclass(frozen=True)
class ForestSpec:
    """Jeden las podziału (jeden wariant z Config.forest_variants)."""
    n_trees: int
    max_depth: int | None                   # None = bez limitu
    class_weight: str | None                # None = bez wag
    model: str | None = None                # None = las losowy, inaczej np. "bagging_lr"
    bag_max_features: float | None = None   # None przy lesie losowym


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
    # [forest] i [forest.per_dataset.<zbiór>]: wartości każdego klucza, zawsze krotka (z TOML
    # skalar albo lista); więcej niż jedna = warianty lasu (forest_variants)
    n_trees: tuple[int, ...]
    max_depth: tuple[int | None, ...]       # None = bez limitu ("none" w TOML)
    class_weight: tuple[str | None, ...]    # None = bez wag ("none" w TOML)
    model: tuple[str | None, ...]           # None = las losowy ("rf" w TOML)
    bag_max_features: tuple[float, ...]     # udział cech członka baggingu (bez znaczenia dla rf)
    forest_per_dataset: dict[str, dict[str, tuple[Any, ...]]]
    # [[methods]]: jeden słownik na blok, np. {"type": "ib_pruning", "pi": 0.98}
    methods: list[dict[str, Any]]

    @property
    def name(self) -> str:
        """Ścieżka configu do kolumny config pliku wyników: względem katalogu głównego."""
        if self.path.is_relative_to(ROOT):
            return self.path.relative_to(ROOT).as_posix()
        return str(self.path)

    def forest_params(self, dataset: str | None) -> dict[str, tuple[Any, ...]]:
        """Klucze FOREST_KEYS dla zbioru: wartości z [forest] z jego nadpisaniami
        (forest_variants); dataset = None -> same wartości z [forest]."""
        return {"n_trees": self.n_trees, "max_depth": self.max_depth,
                "class_weight": self.class_weight, "model": self.model,
                "bag_max_features": self.bag_max_features,
                **self.forest_per_dataset.get(dataset or "", {})}

    def forest_variants(self, dataset: str | None) -> list[ForestSpec]:
        """Lasy jednego podziału zbioru: każda kombinacja wartości forest_params, w kolejności
        z configu (np. class_weight = ["none", "balanced"] -> dwa lasy z tym samym seedem
        i podziałem, czyli porównanie w parach). Las losowy nie ma bag_max_features (None),
        więc jego kombinacje różniące się tylko tym kluczem dają jeden las."""
        p = self.forest_params(dataset)
        specs: list[ForestSpec] = []
        for combo in itertools.product(*(p[k] for k in FOREST_KEYS)):
            spec = ForestSpec(*combo)
            if spec.model is None:
                spec = replace(spec, bag_max_features=None)
            if spec not in specs:
                specs.append(spec)
        return specs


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
    check_choice(where, "class_weight", value, CLASS_WEIGHTS)
    return None if value == "none" else value


def _model(value: Any, where: str) -> str | None:
    if value == "rf":
        return None
    try:
        base_estimator(value)
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from None
    return cast(str, value)


def _bag_max_features(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1:
        raise ValueError(f"{where}: bag_max_features must be a number in (0, 1], got {value!r}")
    return float(value)


FOREST_PARSERS = {"n_trees": _n_trees, "max_depth": _max_depth, "class_weight": _class_weight,
                  "model": _model, "bag_max_features": _bag_max_features}


def _forest_values(key: str, value: Any, where: str) -> tuple[Any, ...]:
    """Wartości klucza lasu jako krotka: skalar z TOML -> jedna, lista (niepusta, bez
    powtórzeń) -> warianty."""
    parse = FOREST_PARSERS[key]
    parsed = tuple(parse(v, where) for v in (value if isinstance(value, list) else [value]))
    if not parsed or len(set(parsed)) != len(parsed):
        raise ValueError(f"{where}: {key} list must be non-empty without repeats, got {value!r}")
    return parsed


def _per_dataset(tables: dict[str, Any]) -> dict[str, dict[str, tuple[Any, ...]]]:
    out: dict[str, dict[str, tuple[Any, ...]]] = {}
    for name, table in tables.items():
        where = f"[forest.per_dataset.{name}]"
        if not isinstance(table, dict):
            raise ValueError(f"{where}: expected a table of {FOREST_KEYS}, got {table!r}")
        unknown = sorted(set(table) - set(FOREST_KEYS))
        if unknown:
            raise ValueError(f"{where}: unknown keys {unknown}, expected from {FOREST_KEYS}")
        out[name] = {k: _forest_values(k, v, where) for k, v in table.items()}
    return out


def _check_ensembles(cfg: Config) -> None:
    """Bagging (model inny niż "rf") tylko w klasyfikacji i bez max_depth, a class_weight tylko
    "none" albo "balanced" i nie dla sieci (data.base_estimator): w każdym lesie z [forest]
    i z każdego nadpisania per_dataset."""
    for dataset in [None, *cfg.forest_per_dataset]:
        where = "[forest]" if dataset is None else f"[forest.per_dataset.{dataset}]"
        for spec in cfg.forest_variants(dataset):
            if spec.model is None:
                continue
            if cfg.task != "classification":
                raise ValueError(f'{where}: model = "{spec.model}" applies to classification '
                                 f'only (task = "{cfg.task}"), use model = "rf"')
            if spec.max_depth is not None:
                raise ValueError(f'{where}: model = "{spec.model}" needs max_depth = "none" '
                                 f"(got {spec.max_depth}; max_depth applies to trees only)")
            try:
                base_estimator(spec.model, class_weight=spec.class_weight)
            except ValueError as e:
                raise ValueError(f"{where}: {e}") from None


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
    check_choice("[benchmark]", "task", task, TASKS)
    val_forest = bench.get("val_forest", "separate")
    check_choice("[benchmark]", "val_forest", val_forest, VAL_FORESTS)
    class_weight = _forest_values("class_weight", forest.get("class_weight", "none"), "[forest]")
    per_dataset = _per_dataset(forest.get("per_dataset", {}))
    weighted = [class_weight, *(t.get("class_weight", ()) for t in per_dataset.values())]
    if task == "regression" and any(cw is not None for cws in weighted for cw in cws):
        raise ValueError('[forest] class_weight applies to classification forests only '
                         '(task = "regression")')

    cfg = Config(
        path=path,
        seed=int(raw["seed"]),
        task=cast(Task, task),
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
        n_trees=_forest_values("n_trees", forest["n_trees"], "[forest]"),
        max_depth=_forest_values("max_depth", forest.get("max_depth", "none"), "[forest]"),
        class_weight=class_weight,
        model=_forest_values("model", forest.get("model", "rf"), "[forest]"),
        bag_max_features=_forest_values("bag_max_features",
                                        forest.get("bag_max_features", BAG_MAX_FEATURES),
                                        "[forest]"),
        forest_per_dataset=per_dataset,
        methods=list(raw.get("methods", [])),
    )
    _check_ensembles(cfg)
    return cfg


def config_seed(path: str | Path | None = None) -> int:
    """Sam klucz seed (seed generowania zbiorów syntetycznych) bez sprawdzania reszty pliku."""
    with config_path(path).open("rb") as f:
        return int(tomllib.load(f)["seed"])
