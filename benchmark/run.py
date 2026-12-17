"""Benchmark metod inferencji (opis: docs/kod/benchmark/run.md):

    python -m benchmark [CONFIG] [--resume]        (z katalogu głównego repozytorium)

CONFIG domyślnie config.toml w katalogu głównym. Pętla: zbiór -> seed -> fold -> las(y) ->
nowe instancje metod -> pomiar -> zapis surowych wyników do out_file (.parquet). Metryki
liczy z pliku analysis2/ (docs/kod/analysis2/)."""
import argparse
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from quick_inference import InferenceMethod

from .config import Config, ForestSpec, load_config
from .data import (IntIndex, can_stratify, dataset_path, dropped_columns, find_datasets,
                   load_dataset, make_splits, train_forest, val_split)
from .measure import ForestMethods, measure_forest
from .methods import TrainSet, build_methods, methods_for_forest, uses_val
from .paths import DATA_DIR, ROOT
from .storage import BenchmarkSuite, StoredRuns, code_version


class TrainData(NamedTuple):
    """Dane jednego lasu: część ucząca i zbiór walidacyjny, którego las nie widział (tylko
    las "train_no_val"; dla metod z calib = "val")."""
    X: Any
    y: Any
    X_val: Any = None
    y_val: Any = None


@dataclass(frozen=True)
class Split:
    """Jeden podział zbioru (seed, fold): zbiór testowy i dane każdego lasu."""
    seed: int
    fold: int
    test_idx: IntIndex                  # wiersze zbioru w zbiorze testowym (kolumna test_idx)
    X_test: Any
    y_test: Any
    train: dict[TrainSet, TrainData]


ForestPlan = dict[TrainSet, frozenset[str]]     # las jednego podziału -> nazwy jego metod


def plan_forests(cfg: Config, methods: Sequence[InferenceMethod]) -> ForestPlan:
    """Lasy jednego podziału i metody każdego z nich: jedyne miejsce tej decyzji.

    Przy val_size > 0 i val_forest = "separate" metody out-of-bag i bez kalibracji dostają las
    uczony na całej części uczącej, a metody z calib = "val" las uczony na niej bez zbioru
    walidacyjnego: obie strategie mają ten sam budżet danych i ten sam zbiór testowy
    (methods_for_forest; metody odniesienia idą do obu). Bez metod z calib = "val" drugi las
    nie powstaje. val_forest = "shared": jeden las bez zbioru walidacyjnego dla wszystkich."""
    names = frozenset(m.name for m in methods)
    if cfg.val_size == 0:
        return {"train": names}
    if cfg.val_forest == "shared":
        return {"train_no_val": names}
    if not any(uses_val(m) for m in methods):
        return {"train": names}
    return {ts: frozenset(m.name for m in methods_for_forest(methods, ts))
            for ts in ("train", "train_no_val")}


def iter_splits(cfg: Config, X: Any, y: Any, stratified: bool,
                train_sets: Collection[TrainSet]) -> Iterator[Split]:
    """Podziały zbioru dla każdego seeda, z danymi lasów train_sets. Przy walidacji
    krzyżowej każda próbka jest w zbiorze testowym dokładnie raz na seed."""
    for seed in cfg.seeds:
        for fold, train_idx, test_idx in make_splits(y, seed, cfg.folds, cfg.test_size,
                                                     stratified):
            train: dict[TrainSet, TrainData] = {}
            if "train" in train_sets:
                train["train"] = TrainData(X[train_idx], y[train_idx])
            if "train_no_val" in train_sets:
                # zbiór walidacyjny odłożony z części uczącej przed treningiem lasu
                fit_idx, val_idx = val_split(train_idx, y, cfg.val_size, cfg.test_size, seed,
                                             stratified)
                train["train_no_val"] = TrainData(X[fit_idx], y[fit_idx], X[val_idx], y[val_idx])
            yield Split(seed, fold, test_idx, X[test_idx], y[test_idx], train)


def run_metadata(cfg: Config, dataset: Mapping[str, Any], split: Split, train_set: TrainSet,
                 forest: ForestSpec, git_rev: str | None) -> dict[str, Any]:
    """Wszystkie kolumny przebiegu i pochodzenia pliku wyników (storage.RUN_COLS,
    PROVENANCE_COLS) jednego lasu, złożone przed jego treningiem: według nich --resume pomija
    zapisane metody (StoredRuns). T i l wynikają z ustawień i y_train; run_forest sprawdza, że
    wytrenowany las ma te same. folds: 0 = podział train/test; test_size: udział testu (1/K
    przy walidacji krzyżowej); l = 0 w regresji; n_online: najwyżej n_test."""
    data = split.train[train_set]
    n_test = len(split.test_idx)
    return {**dataset, "task": cfg.task, "seed": split.seed, "folds": cfg.folds,
            "fold": split.fold, "test_size": cfg.test_size, "val_size": cfg.val_size,
            "train_set": train_set, "T": forest.n_trees, "max_depth": forest.max_depth,
            # None = las bez wag (też w plikach sprzed tej kolumny, więc tożsamość się zgadza);
            # model i bag_max_features: None = las losowy (jak wyżej w starszych plikach)
            "class_weight": forest.class_weight, "model": forest.model,
            "bag_max_features": forest.bag_max_features,
            "l": 0 if cfg.task == "regression" else len(np.unique(data.y)),
            "n_train": len(data.X), "n_test": n_test, "n_online": min(cfg.n_online, n_test),
            "n_repeats": cfg.n_repeats, "sklearn_soft_voting": cfg.sklearn_soft_voting,
            "config": cfg.name, "git_rev": git_rev}


def _show(values: tuple[Any, ...]) -> str:
    """Wartości klucza lasu do logu: jedna bez nawiasów, warianty jako lista."""
    return str(values[0]) if len(values) == 1 else str(list(values))


def _show_models(models: tuple[str | None, ...]) -> str:
    """Modele do logu, las losowy (None) jako "rf"."""
    return _show(tuple("rf" if m is None else m for m in models))


def print_header(cfg: Config, datasets: Sequence[Path], forests: Sequence[str],
                 names: Sequence[str], git_rev: str | None, out_file: Path,
                 resume: bool) -> None:
    print(f"config: {cfg.path} | code: {git_rev or 'unknown (no git)'}")
    split = (f"{cfg.folds}-fold cross-validation per seed" if cfg.folds
             else f"train/test split per seed, test_size={cfg.test_size:g}")
    print(f"task={cfg.task} | {len(datasets)} datasets | seeds={cfg.seeds} | "
          f"modes={','.join(cfg.modes)}")
    print(f"split: {split} (stratified in classification) | val_size={cfg.val_size}")
    print(f"forest: {_show(cfg.n_trees)} trees, max_depth={_show(cfg.max_depth)}"
          + (f", class_weight={_show(cfg.class_weight)}" if cfg.class_weight != (None,) else "")
          + (f", model={_show_models(cfg.model)}, bag_max_features={_show(cfg.bag_max_features)}"
             if cfg.model != (None,) else "")
          + " | "
          f"rf_sklearn={'on' if cfg.sklearn_soft_voting else 'off'} | "
          f"n_online={cfg.n_online}, n_repeats={cfg.n_repeats}")
    print(f"forests per split: {', '.join(forests)}"
          + (f" (val_forest={cfg.val_forest})" if cfg.val_size > 0 else ""))
    stems = {p.stem for p in datasets}
    for ds in cfg.forest_per_dataset:
        # nadpisanie zbioru spoza przebiegu nie jest błędem (config bywa wspólny dla kilku
        # list datasets), ale literówka w nazwie byłaby niewidoczna
        note = "" if ds in stems else "  (not in datasets, ignored)"
        params = cfg.forest_params(ds)
        params["model"] = tuple("rf" if m is None else m for m in params["model"])
        print(f"forest override {ds}: "
              f"{', '.join(f'{k}={_show(v)}' for k, v in params.items())}{note}")
        variants = cfg.forest_variants(ds)
        if len(variants) > 1:
            print(f"  {len(variants)} forests per split (forest variants, paired by seed)")
    print(f"methods ({len(names)}): {', '.join(names)}")
    print(f"results: {out_file}" + (" (resume: rows already there are skipped)" if resume else ""))


class BenchmarkRun:
    """Stan jednego uruchomienia benchmarku: config, plik wyników, metody do pominięcia."""

    def __init__(self, cfg: Config, resume: bool) -> None:
        self.cfg = cfg
        self.out_file = DATA_DIR / cfg.out_file
        self.resume = resume or cfg.skip_existing
        self.git_rev = code_version(ROOT)
        # bloki [[methods]] innego zadania niż cfg.task są pomijane; budowa tutaj tylko po to,
        # żeby błąd configu wyszedł przed pierwszym lasem
        methods = build_methods(cfg.methods, cfg.sklearn_soft_voting, cfg.task)
        self.names = [m.name for m in methods]
        self.forests = plan_forests(cfg, methods)
        self.datasets = find_datasets(cfg.datasets)
        # każdy przebieg trafia od razu do pliku części, save() scala je z out_file; części po
        # przerwanym uruchomieniu są scalane przed odczytem StoredRuns, żeby resume je widział
        self.suite = BenchmarkSuite(self.out_file)
        self.suite.recover()
        self.stored = StoredRuns(self.out_file) if self.resume else None
        self.skipped: set[tuple[str, str]] = set()  # (metoda, błąd) już zgłoszone
        self.n_resumed = 0                          # (przebieg, metoda) pominięte przy resume

    def run(self) -> None:
        print_header(self.cfg, self.datasets, self.forests, self.names, self.git_rev,
                     self.out_file, self.resume)
        for path in self.datasets:
            self.run_dataset(path)
        try:
            self.suite.save()
        except OSError as e:
            raise SystemExit(f"results not merged into {self.out_file} ({e}); the runs are "
                             f"kept in {self.suite.parts_dir} and are merged on the next run "
                             f"with this out_file") from None
        print(f"saved {len(self.suite)} runs to {self.out_file}"
              + (f"; {self.n_resumed} (run, method) pairs were already there"
                 if self.resume else ""))

    def run_dataset(self, path: Path) -> None:
        cfg = self.cfg
        X, y = load_dataset(path, cfg.drop_columns)
        stratified = can_stratify(y, cfg.task, cfg.folds)
        if cfg.task == "classification" and not stratified:
            print(f"  {path.stem}: a class has fewer than {max(cfg.folds, 2)} samples, "
                  f"splits are not stratified")
        dataset = {"dataset": path.stem, "dataset_path": dataset_path(path),
                   "stratified": stratified,
                   # kolumny faktycznie pominięte w tym pliku; "" = żadna
                   "drop_columns": ",".join(dropped_columns(path, cfg.drop_columns))}
        # warianty lasu (np. class_weight = ["none", "balanced"], model = ["rf", "bagging_lr"])
        # na tym samym podziale
        variants = cfg.forest_variants(path.stem)
        for split in iter_splits(cfg, X, y, stratified, self.forests):
            for forest in variants:
                for train_set in self.forests:
                    metadata = run_metadata(cfg, dataset, split, train_set, forest,
                                            self.git_rev)
                    self.run_forest(split, train_set, forest, metadata)

    def todo_methods(self, train_set: TrainSet,
                     metadata: Mapping[str, Any]) -> list[InferenceMethod]:
        """Nowe instancje metod dla lasu (fit dobiera np. tablicę IB do T i l, a metody
        z kalibracją kalibrują się na tym lesie); przy resume bez tych, które są już w pliku."""
        cfg = self.cfg
        methods = [m for m in build_methods(cfg.methods, cfg.sklearn_soft_voting, cfg.task)
                   if m.name in self.forests[train_set]]
        if self.stored is None:
            return methods
        todo = [m for m in methods
                if not all(self.stored.has(metadata, mode, m.name) for mode in cfg.modes)]
        self.n_resumed += len(methods) - len(todo)
        return todo

    def fit_methods(self, fm: ForestMethods, methods: Sequence[InferenceMethod],
                    dataset: str) -> None:
        """Dopasowuje metody do lasu fm; metodę, której fit się nie udał (np. brak tablicy IB
        dla l >= 4), pomija z ostrzeżeniem wypisanym raz na (metoda, błąd)."""
        for method in methods:
            try:
                fm.add_method(method)
            except (ValueError, FileNotFoundError) as e:
                if (method.name, str(e)) not in self.skipped:
                    self.skipped.add((method.name, str(e)))
                    hint = (" (calib = 'val' needs benchmark.val_size > 0)"
                            if uses_val(method) and self.cfg.val_size == 0 else "")
                    print(f"  skip {method.name} on {dataset} (shown once): {e}{hint}")

    def run_forest(self, split: Split, train_set: TrainSet, forest: ForestSpec,
                   metadata: Mapping[str, Any]) -> None:
        """Las jednego podziału: trening, fit metod, pomiar, zapis części."""
        cfg = self.cfg
        data = split.train[train_set]
        prefix = (f"{metadata['dataset']:<24} seed={split.seed:<2}"
                  + (f" fold={split.fold}" if cfg.folds else "") + f" {train_set:<12}"
                  + (f" cw={forest.class_weight}" if forest.class_weight else "")
                  + (f" {forest.model} mf={forest.bag_max_features:g}" if forest.model else ""))
        start = time.perf_counter()
        methods = self.todo_methods(train_set, metadata)
        if not methods:
            print(f"{prefix} already stored, skipped")
            return

        rf = train_forest(data.X, data.y, forest.n_trees, forest.max_depth, split.seed,
                          cfg.task, forest.class_weight, forest.model, forest.bag_max_features)
        t_train = time.perf_counter() - start
        fm = ForestMethods(rf, data.X, data.y, data.X_val, data.y_val)
        if (fm.T, fm.l) != (metadata["T"], metadata["l"]):
            raise RuntimeError(f"forest has T={fm.T}, l={fm.l}, but the run identity used by "
                               f"--resume says T={metadata['T']}, l={metadata['l']}")
        self.fit_methods(fm, methods, metadata["dataset"])
        if not fm.methods:
            print(f"  skip {metadata['dataset']} ({train_set}): no method fits this forest")
            return

        run_start = time.perf_counter()
        frame = measure_forest(fm, split.X_test, split.y_test, split.test_idx, cfg.modes,
                               cfg.n_online, cfg.n_repeats, cfg.save_proba)
        t_run = time.perf_counter() - run_start
        self.suite.add(frame.assign(**metadata))
        # czas: trening lasu, fit metod (kalibracja), predykcje; reszta to głównie zapis
        t_fit = sum(fm.fit_times.values())
        slowest = sorted(fm.fit_times.items(), key=lambda kv: -kv[1])[:3]
        print(f"{prefix} {time.perf_counter() - start:4.0f}s  "
              f"{len(fm.methods)} methods | train {t_train:.1f}s, fit {t_fit:.1f}s, "
              f"run {t_run:.1f}s | slowest fit: "
              + ", ".join(f"{name} {s:.1f}s" for name, s in slowest))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m benchmark",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("config", nargs="?", help="settings file (default: config.toml)")
    parser.add_argument("--resume", action="store_true",
                        help="skip methods whose rows are already in out_file "
                             "(same as [benchmark] skip_existing = true)")
    args = parser.parse_args(argv)
    BenchmarkRun(load_config(args.config), args.resume).run()
