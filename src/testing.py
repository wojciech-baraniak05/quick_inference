# %%
"""Benchmark metod inferencji; wszystkie ustawienia są w config.toml albo w pliku podanym
w argumencie: python testing.py ../configs/classification_all.toml. Zapisuje surowe
wyniki do pliku .parquet; metryki i podsumowanie: python analysis/summary.py."""
import os
import sys
import time

# plik ustawień z argumentu musi trafić do QI_CONFIG przed importem config; w komórkach
# VS Code sys.argv to argumenty jądra, więc brany jest tylko argument kończący się na .toml
if len(sys.argv) > 1 and sys.argv[1].endswith(".toml"):
    os.environ["QI_CONFIG"] = sys.argv[1]

from sklearn.model_selection import train_test_split

import config as cfg
from benchmarking import (DATA_DIR, Benchmark, BenchmarkSuite, ForestMethods, check_modes,
                          code_version, dataset_path, dropped_columns, find_datasets,
                          load_dataset, train_forest)
from methods import build_methods, methods_for_forest, uses_val

# %%
MODES = check_modes(cfg.MODES)
if not 0 <= cfg.VAL_SIZE < 1 - cfg.TEST_SIZE:
    raise ValueError(f"val_size must be in [0, 1 - test_size), got {cfg.VAL_SIZE} "
                     f"(test_size = {cfg.TEST_SIZE})")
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

print(f"config: {cfg.CONFIG_PATH} | code: {GIT_REV or 'unknown (no git)'}")
print(f"task={cfg.TASK} | {len(datasets)} datasets | seeds={cfg.SEEDS} | "
      f"modes={','.join(MODES)}")
print(f"forest: {cfg.N_TREES} trees, max_depth={cfg.MAX_DEPTH} | "
      f"rf_sklearn={'on' if cfg.SKLEARN_SOFT_VOTING else 'off'} | test_size={cfg.TEST_SIZE}, "
      f"val_size={cfg.VAL_SIZE}, n_online={cfg.N_ONLINE}, n_repeats={cfg.N_REPEATS}")
print(f"forests per seed: {', '.join(FORESTS)}"
      + (f" (val_forest={cfg.VAL_FOREST})" if cfg.VAL_SIZE > 0 else ""))
stems = {p.stem for p in datasets}
for ds, params in cfg.FOREST_PER_DATASET.items():
    # nadpisanie zbioru spoza tego przebiegu nie jest błędem (config bywa wspólny dla kilku
    # list datasets), ale literówka w nazwie byłaby niewidoczna, więc ją pokazujemy
    note = "" if ds in stems else "  (not in datasets, ignored)"
    print(f"forest override {ds}: "
          f"{', '.join(f'{k}={v}' for k, v in cfg.forest_params(ds).items())}{note}")
print(f"methods ({len(names)}): {', '.join(names)}")
print(f"results: {OUT_FILE}")

# %%
# out_file: każdy przebieg jest dopisywany do pliku .parquet od razu po policzeniu
suite = BenchmarkSuite(OUT_FILE)
skipped: set[tuple[str, str]] = set()      # (metoda, błąd) już zgłoszone: raz, nie co seed i zbiór

for path in datasets:
    X, y = load_dataset(path, cfg.DROP_COLUMNS)
    forest = cfg.forest_params(path.stem)      # [forest] z nadpisaniami dla tego zbioru
    dropped = ",".join(dropped_columns(path, cfg.DROP_COLUMNS))  # "" = wszystkie kolumny

    for seed in cfg.SEEDS:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=cfg.TEST_SIZE, random_state=seed)
        # dane lasu: forest_data -> (X, y, X_val, y_val); X_val tylko dla lasu, który go nie widział
        data = {"train": (X_train, y_train, None, None)}
        if cfg.VAL_SIZE > 0:
            # zbiór walidacyjny z danych uczących, odłożony przed treningiem lasu: las go nie
            # widzi; val_size to część całego zbioru, więc tu dzielimy przez 1 - test_size
            X_fit, X_val, y_fit, y_val = train_test_split(
                X_train, y_train, test_size=cfg.VAL_SIZE / (1 - cfg.TEST_SIZE),
                random_state=seed)
            data["train_no_val"] = (X_fit, y_fit, X_val, y_val)

        for forest_data in FORESTS:
            start = time.perf_counter()
            X_f, y_f, X_v, y_v = data[forest_data]
            rf = train_forest(X_f, y_f, forest["n_trees"], forest["max_depth"], seed, cfg.TASK)

            # nowe instancje metod dla każdego lasu (fit dobiera np. tablicę IB do T i l,
            # a HYPER, MARGIN i metody własne kalibrują się na predykcjach out-of-bag albo,
            # z calib = "val", na zbiorze walidacyjnym)
            methods = build_methods(cfg.METHODS, cfg.SKLEARN_SOFT_VOTING, cfg.TASK)
            if SPLIT_METHODS:
                methods = methods_for_forest(methods, forest_data)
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

            b = Benchmark(m, X_test, y_test,
                          metadata={"dataset": path.stem, "dataset_path": dataset_path(path),
                                    "seed": seed, "task": cfg.TASK,
                                    "n_trees": forest["n_trees"],
                                    "max_depth": forest["max_depth"],
                                    "test_size": cfg.TEST_SIZE, "val_size": cfg.VAL_SIZE,
                                    "drop_columns": dropped,
                                    # na czym uczono las i ile miał próbek uczących
                                    "forest_data": forest_data, "n_train": len(X_f),
                                    "sklearn_soft_voting": cfg.SKLEARN_SOFT_VOTING,
                                    "config": CONFIG_NAME, "git_rev": GIT_REV},
                          n_online=cfg.N_ONLINE, n_repeats=cfg.N_REPEATS,
                          save_proba=cfg.SAVE_PROBA)
            b.run(modes=MODES)
            b.release()                 # las i dane nie są już potrzebne
            suite.add(b)                # od razu w pliku wyników
            elapsed = time.perf_counter() - start
            print(f"{path.stem:<24} seed={seed:<2} {forest_data:<12} {elapsed:4.0f}s  "
                  f"{len(m.methods)} methods")

# %%
suite.save()                        # przebiegi są już zapisane; to dopisuje ewentualne zaległe
print(f"saved {len(suite)} runs to {OUT_FILE}")
print("metrics and summary: python analysis/summary.py")

# %%
