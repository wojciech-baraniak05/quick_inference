# %%
"""Benchmark metod inferencji; wszystkie ustawienia są w config.toml albo w pliku podanym
w argumencie: python testing.py ../configs/binary_config_main.toml. Zapisuje surowe
wyniki do pliku .parquet; metryki i podsumowanie: python analysis/summary.py."""
import os
import sys
import time

# plik ustawień z argumentu musi trafić do QI_CONFIG przed importem config; w komórkach
# VS Code sys.argv to argumenty jądra, więc brany jest tylko argument kończący się na .toml
if len(sys.argv) > 1 and sys.argv[1].endswith(".toml"):
    os.environ["QI_CONFIG"] = sys.argv[1]
# --resume: metody, których wiersze z tymi samymi ustawieniami przebiegu są już w out_file, są
# pomijane, a las, dla którego nie zostało nic do policzenia, nie jest nawet trenowany (to samo
# daje [benchmark] skip_existing = true)
RESUME_FLAG = "--resume" in sys.argv[1:]

import numpy as np

import config as cfg
from benchmarking import (DATA_DIR, Benchmark, BenchmarkSuite, ForestMethods, StoredRuns,
                          can_stratify, check_modes, code_version, dataset_path,
                          dropped_columns, find_datasets, load_dataset, make_splits,
                          run_settings, train_forest, val_split)
from methods import build_methods, methods_for_forest, uses_val

# %%
MODES = check_modes(cfg.MODES)          # test_size, folds i val_size sprawdza config.py
OUT_FILE = DATA_DIR / cfg.OUT_FILE
# walidacja configu; bloki [[methods]] innego zadania niż cfg.TASK są pomijane
_methods = build_methods(cfg.METHODS, cfg.SKLEARN_SOFT_VOTING, cfg.TASK)
names = [m.name for m in _methods]
# lasy jednego seeda: (dane lasu, czy dzielić metody między lasy). Przy val_size > 0
# i val_forest = "separate" metody out-of-bag i bez kalibracji dostają las uczony na całej
# części uczącej, a metody z calib = "val" las uczony na niej bez zbioru walidacyjnego,
# czyli obie strategie mają ten sam budżet danych i ten sam zbiór testowy. Bez metod
# z calib = "val" drugi las nie powstaje.
if cfg.VAL_SIZE == 0:
    FORESTS, SPLIT_METHODS = ["train"], False
elif cfg.VAL_FOREST == "shared":
    FORESTS, SPLIT_METHODS = ["train_no_val"], False
elif any(uses_val(m) for m in _methods):
    FORESTS, SPLIT_METHODS = ["train", "train_no_val"], True
else:
    FORESTS, SPLIT_METHODS = ["train"], True
datasets = find_datasets(cfg.DATASETS)
# pochodzenie wierszy w pliku wyników (nie należy do tożsamości przebiegu, storage.py)
CONFIG_NAME = (cfg.CONFIG_PATH.relative_to(cfg.ROOT).as_posix()
               if cfg.CONFIG_PATH.is_relative_to(cfg.ROOT) else str(cfg.CONFIG_PATH))
GIT_REV = code_version(cfg.ROOT)
RESUME = RESUME_FLAG or cfg.SKIP_EXISTING

print(f"config: {cfg.CONFIG_PATH} | code: {GIT_REV or 'unknown (no git)'}")
SPLIT = (f"{cfg.FOLDS}-fold cross-validation per seed" if cfg.FOLDS
         else f"train/test split per seed, test_size={cfg.TEST_SIZE:g}")
print(f"task={cfg.TASK} | {len(datasets)} datasets | seeds={cfg.SEEDS} | "
      f"modes={','.join(MODES)}")
print(f"split: {SPLIT} (stratified in classification) | val_size={cfg.VAL_SIZE}")
print(f"forest: {cfg.N_TREES} trees, max_depth={cfg.MAX_DEPTH} | "
      f"rf_sklearn={'on' if cfg.SKLEARN_SOFT_VOTING else 'off'} | "
      f"n_online={cfg.N_ONLINE}, n_repeats={cfg.N_REPEATS}")
print(f"forests per split: {', '.join(FORESTS)}"
      + (f" (val_forest={cfg.VAL_FOREST})" if cfg.VAL_SIZE > 0 else ""))
stems = {p.stem for p in datasets}
for ds, params in cfg.FOREST_PER_DATASET.items():
    # nadpisanie zbioru spoza tego przebiegu nie jest błędem (config bywa wspólny dla kilku
    # list datasets), ale literówka w nazwie byłaby niewidoczna, więc ją pokazujemy
    note = "" if ds in stems else "  (not in datasets, ignored)"
    print(f"forest override {ds}: "
          f"{', '.join(f'{k}={v}' for k, v in cfg.forest_params(ds).items())}{note}")
print(f"methods ({len(names)}): {', '.join(names)}")
print(f"results: {OUT_FILE}" + (" (resume: rows already there are skipped)" if RESUME else ""))

# %%
# out_file: każdy przebieg trafia od razu po policzeniu do pliku części (<out_file>.parts/),
# a na końcu części są scalane z plikiem wyników jednym zapisem; części przerwanego przebiegu
# scala następne uruchomienie
suite = BenchmarkSuite(OUT_FILE)
skipped: set[tuple[str, str]] = set()      # (metoda, błąd) już zgłoszone: raz, nie co seed i zbiór
# --resume: tożsamości wierszy już zapisanych (po scaleniu części przerwanego przebiegu)
stored = StoredRuns(OUT_FILE) if RESUME else None
n_resumed = 0                               # (przebieg, metoda) pominięte, bo są w pliku

for path in datasets:
    X, y = load_dataset(path, cfg.DROP_COLUMNS)
    forest = cfg.forest_params(path.stem)      # [forest] z nadpisaniami dla tego zbioru
    dropped = ",".join(dropped_columns(path, cfg.DROP_COLUMNS))  # "" = wszystkie kolumny
    # klasyfikacja: podziały stratyfikowane, o ile każda klasa ma dość próbek
    stratified = can_stratify(y, cfg.TASK, cfg.FOLDS)
    if cfg.TASK == "classification" and not stratified:
        print(f"  {path.stem}: a class has fewer than {max(cfg.FOLDS, 2)} samples, "
              f"splits are not stratified")
    # przebieg = (seed, fold); przy walidacji krzyżowej K przebiegów na seed, a każda próbka
    # jest w zbiorze testowym dokładnie raz na seed
    splits = [(seed, fold, train, test) for seed in cfg.SEEDS
              for fold, train, test in make_splits(y, seed, cfg.FOLDS, cfg.TEST_SIZE,
                                                   stratified)]

    for seed, fold, train_idx, test_idx in splits:
        X_test, y_test = X[test_idx], y[test_idx]
        # dane lasu: forest_data -> (X, y, X_val, y_val); X_val tylko dla lasu, który go nie widział
        data = {"train": (X[train_idx], y[train_idx], None, None)}
        if cfg.VAL_SIZE > 0:
            # zbiór walidacyjny z danych uczących, odłożony przed treningiem lasu: las go nie
            # widzi; val_size to część całego zbioru
            fit_idx, val_idx = val_split(train_idx, y, cfg.VAL_SIZE, cfg.TEST_SIZE, seed,
                                         stratified)
            data["train_no_val"] = (X[fit_idx], y[fit_idx], X[val_idx], y[val_idx])
        label = f"seed={seed:<2}" + (f" fold={fold}" if cfg.FOLDS else "")

        for forest_data in FORESTS:
            start = time.perf_counter()
            X_f, y_f, X_v, y_v = data[forest_data]
            # metadane przebiegu (kolumny pliku wyników); Benchmark dopisuje do nich run_settings.
            # folds: 0 = jeden podział train/test, K = K-fold; fold: numer foldu (0 przy
            # podziale train/test); test_size: udział testu (1/K przy walidacji krzyżowej)
            metadata = {"dataset": path.stem, "dataset_path": dataset_path(path),
                        "seed": seed, "folds": cfg.FOLDS, "fold": fold,
                        "stratified": stratified, "task": cfg.TASK,
                        "n_trees": forest["n_trees"], "max_depth": forest["max_depth"],
                        "test_size": cfg.TEST_SIZE, "val_size": cfg.VAL_SIZE,
                        "drop_columns": dropped,
                        # na czym uczono las i ile miał próbek uczących
                        "forest_data": forest_data, "n_train": len(X_f),
                        "sklearn_soft_voting": cfg.SKLEARN_SOFT_VOTING,
                        "config": CONFIG_NAME, "git_rev": GIT_REV}

            # nowe instancje metod dla każdego lasu (fit dobiera np. tablicę IB do T i l,
            # a HYPER, MARGIN i metody własne kalibrują się na predykcjach out-of-bag albo,
            # z calib = "val", na zbiorze walidacyjnym)
            methods = build_methods(cfg.METHODS, cfg.SKLEARN_SOFT_VOTING, cfg.TASK)
            if SPLIT_METHODS:
                methods = methods_for_forest(methods, forest_data)
            if stored is not None:
                # tożsamość przebiegu przed treningiem: T i l znane z ustawień i y_f
                n_classes = 0 if cfg.TASK == "regression" else len(np.unique(y_f))
                run = {**metadata, **run_settings(cfg.TASK, forest["n_trees"], n_classes,
                                                  len(X_test), cfg.N_ONLINE, cfg.N_REPEATS)}
                todo = [mt for mt in methods
                        if not all(stored.has(run, mode, mt.name) for mode in MODES)]
                n_resumed += len(methods) - len(todo)
                if not todo:
                    print(f"{path.stem:<24} {label} {forest_data:<12} already stored, skipped")
                    continue
                methods = todo

            rf = train_forest(X_f, y_f, forest["n_trees"], forest["max_depth"], seed, cfg.TASK)
            t_train = time.perf_counter() - start
            m = ForestMethods(rf, methods=[], X_train=X_f, y_train=y_f, X_val=X_v, y_val=y_v)
            for method in methods:
                try:
                    m.add_method(method)
                except (ValueError, FileNotFoundError) as e:
                    if (method.name, str(e)) not in skipped:
                        skipped.add((method.name, str(e)))
                        print(f"  skip {method.name} on {path.stem} (shown once): {e}")
            if not m.methods:
                print(f"  skip {path.stem} ({forest_data}): no method fits this forest")
                continue

            b = Benchmark(m, X_test, y_test, metadata=metadata,
                          n_online=cfg.N_ONLINE, n_repeats=cfg.N_REPEATS,
                          save_proba=cfg.SAVE_PROBA, test_idx=test_idx)
            t_fit = sum(m.fit_times.values())
            slowest = sorted(m.fit_times.items(), key=lambda kv: -kv[1])[:3]
            run_start = time.perf_counter()
            b.run(modes=MODES)
            t_run = time.perf_counter() - run_start
            b.release()                 # las i dane nie są już potrzebne
            suite.add(b)                # od razu w pliku części
            elapsed = time.perf_counter() - start
            # czas: trening lasu, fit metod (kalibracja), predykcje (pomiary i y_proba), reszta
            # to głównie zapis; najwolniejsze fity pokazują, gdzie idzie kalibracja
            print(f"{path.stem:<24} {label} {forest_data:<12} {elapsed:4.0f}s  "
                  f"{len(m.methods)} methods | train {t_train:.1f}s, fit {t_fit:.1f}s, "
                  f"run {t_run:.1f}s | slowest fit: "
                  + ", ".join(f"{name} {s:.1f}s" for name, s in slowest))

# %%
try:
    suite.save()                    # części -> plik wyników, jeden odczyt i jeden zapis
except OSError as e:
    raise SystemExit(f"results not merged into {OUT_FILE} ({e}); the runs are kept in "
                     f"{suite.parts_dir} and are merged on the next run with this out_file")
print(f"saved {len(suite)} runs to {OUT_FILE}"
      + (f"; {n_resumed} (run, method) pairs were already there" if RESUME else ""))
print("metrics and summary: python analysis/summary.py")

# %%
