"""Benchmark metod inferencji (opis: docs/kod/benchmark/run.md):

    python -m benchmark [CONFIG] [--resume]        (z katalogu głównego repozytorium)

CONFIG domyślnie config.toml w katalogu głównym. Pętla: zbiór -> seed -> fold -> las(y) ->
nowe instancje metod -> pomiar -> zapis surowych wyników do out_file (.parquet). Metryki
i podsumowanie: python -m analysis.summary."""
import argparse
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from quick_inference import InferenceMethod

from .config import Config, load_config
from .data import (can_stratify, dataset_path, dropped_columns, find_datasets, load_dataset,
                   make_splits, train_forest, val_split)
from .methods import ForestData, build_methods, methods_for_forest, uses_val
from .paths import DATA_DIR, ROOT
from .runner import Benchmark, ForestMethods, run_settings
from .storage import StoredRuns, code_version
from .suite import BenchmarkSuite

# dane lasu: (X, y, X_val, y_val); X_val tylko dla lasu, który go nie widział
ForestInput = tuple[Any, Any, Any, Any]


def plan_forests(cfg: Config, methods: Sequence[InferenceMethod]) -> tuple[list[ForestData], bool]:
    """Lasy jednego podziału i czy dzielić między nie metody (methods_for_forest).

    Przy val_size > 0 i val_forest = "separate" metody out-of-bag i bez kalibracji dostają las
    uczony na całej części uczącej, a metody z calib = "val" las uczony na niej bez zbioru
    walidacyjnego: obie strategie mają ten sam budżet danych i ten sam zbiór testowy. Bez metod
    z calib = "val" drugi las nie powstaje."""
    if cfg.val_size == 0:
        return ["train"], False
    if cfg.val_forest == "shared":
        return ["train_no_val"], False
    if any(uses_val(m) for m in methods):
        return ["train", "train_no_val"], True
    return ["train"], True


def print_header(cfg: Config, datasets: Sequence[Path], forests: Sequence[str],
                 names: Sequence[str], git_rev: str | None, out_file: Path,
                 resume: bool) -> None:
    print(f"config: {cfg.path} | code: {git_rev or 'unknown (no git)'}")
    split = (f"{cfg.folds}-fold cross-validation per seed" if cfg.folds
             else f"train/test split per seed, test_size={cfg.test_size:g}")
    print(f"task={cfg.task} | {len(datasets)} datasets | seeds={cfg.seeds} | "
          f"modes={','.join(cfg.modes)}")
    print(f"split: {split} (stratified in classification) | val_size={cfg.val_size}")
    print(f"forest: {cfg.n_trees} trees, max_depth={cfg.max_depth} | "
          f"rf_sklearn={'on' if cfg.sklearn_soft_voting else 'off'} | "
          f"n_online={cfg.n_online}, n_repeats={cfg.n_repeats}")
    print(f"forests per split: {', '.join(forests)}"
          + (f" (val_forest={cfg.val_forest})" if cfg.val_size > 0 else ""))
    stems = {p.stem for p in datasets}
    for ds in cfg.forest_per_dataset:
        # nadpisanie zbioru spoza przebiegu nie jest błędem (config bywa wspólny dla kilku
        # list datasets), ale literówka w nazwie byłaby niewidoczna
        note = "" if ds in stems else "  (not in datasets, ignored)"
        print(f"forest override {ds}: "
              f"{', '.join(f'{k}={v}' for k, v in cfg.forest_params(ds).items())}{note}")
    print(f"methods ({len(names)}): {', '.join(names)}")
    print(f"results: {out_file}" + (" (resume: rows already there are skipped)" if resume else ""))


def iter_splits(cfg: Config, X: Any, y: Any, stratified: bool
                ) -> Iterator[tuple[int, int, Any, dict[str, ForestInput]]]:
    """(seed, fold, test_idx, dane lasów) dla każdego przebiegu zbioru. Przy walidacji
    krzyżowej każda próbka jest w zbiorze testowym dokładnie raz na seed."""
    for seed in cfg.seeds:
        for fold, train_idx, test_idx in make_splits(y, seed, cfg.folds, cfg.test_size,
                                                     stratified):
            data: dict[str, ForestInput] = {
                "train": (X[train_idx], y[train_idx], None, None)}
            if cfg.val_size > 0:
                # zbiór walidacyjny odłożony z części uczącej przed treningiem lasu
                fit_idx, val_idx = val_split(train_idx, y, cfg.val_size, cfg.test_size, seed,
                                             stratified)
                data["train_no_val"] = (X[fit_idx], y[fit_idx], X[val_idx], y[val_idx])
            yield seed, fold, test_idx, data


class Runner:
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
        self.forests, self.split_methods = plan_forests(cfg, methods)
        self.datasets = find_datasets(cfg.datasets)
        # każdy przebieg trafia od razu do pliku części, save() scala je z out_file
        self.suite = BenchmarkSuite(self.out_file)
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
        print("metrics and summary: python -m analysis.summary")

    def run_dataset(self, path: Path) -> None:
        cfg = self.cfg
        X, y = load_dataset(path, cfg.drop_columns)
        stratified = can_stratify(y, cfg.task, cfg.folds)
        if cfg.task == "classification" and not stratified:
            print(f"  {path.stem}: a class has fewer than {max(cfg.folds, 2)} samples, "
                  f"splits are not stratified")
        dataset_meta = {"dataset": path.stem, "dataset_path": dataset_path(path)}
        dropped = ",".join(dropped_columns(path, cfg.drop_columns))    # "" = wszystkie
        forest = cfg.forest_params(path.stem)
        for seed, fold, test_idx, data in iter_splits(cfg, X, y, stratified):
            label = f"seed={seed:<2}" + (f" fold={fold}" if cfg.folds else "")
            for forest_data in self.forests:
                X_f, y_f, _, _ = data[forest_data]
                # metadane przebiegu (kolumny pliku wyników). folds: 0 = podział train/test;
                # fold: numer foldu; test_size: udział testu (1/K przy walidacji krzyżowej)
                metadata = {**dataset_meta, "seed": seed, "folds": cfg.folds, "fold": fold,
                            "stratified": stratified, "task": cfg.task,
                            "n_trees": forest["n_trees"], "max_depth": forest["max_depth"],
                            "test_size": cfg.test_size, "val_size": cfg.val_size,
                            "drop_columns": dropped,
                            "forest_data": forest_data, "n_train": len(X_f),
                            "sklearn_soft_voting": cfg.sklearn_soft_voting,
                            "config": cfg.name, "git_rev": self.git_rev}
                self.run_forest(f"{path.stem:<24} {label} {forest_data:<12}", metadata,
                                seed, forest, forest_data, data[forest_data],
                                X[test_idx], y[test_idx], test_idx)

    def todo_methods(self, forest_data: ForestData, metadata: dict[str, Any], n_trees: int,
                     y_f: Any, n_test: int) -> list[InferenceMethod]:
        """Nowe instancje metod dla lasu (fit dobiera np. tablicę IB do T i l, a metody
        z kalibracją kalibrują się na tym lesie); przy resume bez tych, które są już w pliku."""
        cfg = self.cfg
        methods = build_methods(cfg.methods, cfg.sklearn_soft_voting, cfg.task)
        if self.split_methods:
            methods = methods_for_forest(methods, forest_data)
        if self.stored is None:
            return methods
        # tożsamość przebiegu przed treningiem: T i l znane z ustawień i y_f
        n_classes = 0 if cfg.task == "regression" else len(np.unique(y_f))
        run = {**metadata, **run_settings(cfg.task, n_trees, n_classes, n_test, cfg.n_online,
                                          cfg.n_repeats)}
        todo = [m for m in methods
                if not all(self.stored.has(run, mode, m.name) for mode in cfg.modes)]
        self.n_resumed += len(methods) - len(todo)
        return todo

    def run_forest(self, prefix: str, metadata: dict[str, Any], seed: int,
                   forest: dict[str, Any], forest_data: ForestData, forest_input: ForestInput,
                   X_test: Any, y_test: Any, test_idx: Any) -> None:
        cfg = self.cfg
        start = time.perf_counter()
        X_f, y_f, X_v, y_v = forest_input
        methods = self.todo_methods(forest_data, metadata, forest["n_trees"], y_f, len(X_test))
        if not methods:
            print(f"{prefix} already stored, skipped")
            return

        rf = train_forest(X_f, y_f, forest["n_trees"], forest["max_depth"], seed, cfg.task)
        t_train = time.perf_counter() - start
        m = ForestMethods(rf, methods=[], X_train=X_f, y_train=y_f, X_val=X_v, y_val=y_v)
        for method in methods:
            try:
                m.add_method(method)
            except (ValueError, FileNotFoundError) as e:   # np. brak tablicy IB dla l >= 4
                if (method.name, str(e)) not in self.skipped:
                    self.skipped.add((method.name, str(e)))
                    print(f"  skip {method.name} on {metadata['dataset']} (shown once): {e}")
        if not m.methods:
            print(f"  skip {metadata['dataset']} ({forest_data}): no method fits this forest")
            return

        b = Benchmark(m, X_test, y_test, metadata=metadata, n_online=cfg.n_online,
                      n_repeats=cfg.n_repeats, save_proba=cfg.save_proba, test_idx=test_idx)
        t_fit = sum(m.fit_times.values())
        slowest = sorted(m.fit_times.items(), key=lambda kv: -kv[1])[:3]
        run_start = time.perf_counter()
        b.run(modes=cfg.modes)
        t_run = time.perf_counter() - run_start
        self.suite.add(b)
        elapsed = time.perf_counter() - start
        # czas: trening lasu, fit metod (kalibracja), predykcje; reszta to głównie zapis
        print(f"{prefix} {elapsed:4.0f}s  "
              f"{len(m.methods)} methods | train {t_train:.1f}s, fit {t_fit:.1f}s, "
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
    Runner(load_config(args.config), args.resume).run()
