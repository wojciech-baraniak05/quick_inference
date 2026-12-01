"""Wszystko wokół metod: config.py, rejestr metod, Benchmark i plik wyników (storage.py,
suite.py). Skrypty analysis/ nie są testowane."""
import importlib
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarking import (DATA_DIR, Benchmark, BenchmarkSuite, ForestMethods, StoredRuns,
                          code_version, dataset_path, dropped_columns, run_columns,
                          run_settings, store_runs)
from benchmarking import suite as suite_module
from methods import (METHOD_TYPES, FullAveraging, FullVoting, Glee, IBPruning, IBRegression,
                     SklearnRF, SklearnRFReg, build_method, build_methods, methods_for_forest)

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------
# config.py
# ---------------------------------------------------------------------------------------

BASE_CONFIG = """
seed = 1
[benchmark]
datasets = ["generated/binary"]
out_file = "results/x.parquet"
modes = ["batch"]
seeds = [1, 2]
test_size = 0.3
n_online = 10
n_repeats = 1
sklearn_soft_voting = true
"""


@pytest.fixture
def load_config(monkeypatch, tmp_path):
    """Świeży import config z QI_CONFIG wskazującym plik z podanym tekstem; po teście
    moduł config wraca do stanu sprzed."""
    saved = sys.modules.get("config")

    def load(text: str):
        path = tmp_path / "cfg.toml"
        path.write_text(BASE_CONFIG + text, encoding="utf-8")
        monkeypatch.setenv("QI_CONFIG", str(path))
        sys.modules.pop("config", None)
        return importlib.import_module("config")

    yield load
    if saved is None:
        sys.modules.pop("config", None)
    else:
        sys.modules["config"] = saved


def test_config_defaults_and_per_dataset_override(load_config):
    cfg = load_config("""
[forest]
n_trees = 51
[forest.per_dataset.big]
max_depth = 7
[forest.per_dataset.small]
n_trees = 11
""")
    assert cfg.TASK == "classification"
    assert cfg.VAL_SIZE == 0.0 and cfg.DROP_COLUMNS == [] and cfg.METHODS == []
    assert cfg.VAL_FOREST == "separate"
    assert cfg.forest_params("other") == {"n_trees": 51, "max_depth": None}  # brak = bez limitu
    assert cfg.forest_params("big") == {"n_trees": 51, "max_depth": 7}
    assert cfg.forest_params("small") == {"n_trees": 11, "max_depth": None}


@pytest.mark.parametrize("forest, match", [
    ("[forest]\nn_trees = true\n", "n_trees must be a positive integer"),
    ("[forest]\nn_trees = 51\nmax_depth = 0\n", "max_depth"),
    ("[forest]\nn_trees = 51\n[forest.per_dataset.x]\nn_tree = 3\n", "unknown keys"),
])
def test_config_forest_validation(load_config, forest, match):
    with pytest.raises(ValueError, match=match):
        load_config(forest)


# ---------------------------------------------------------------------------------------
# registry.py
# ---------------------------------------------------------------------------------------

def test_build_methods_selects_task_and_rejects_duplicates():
    specs = [{"type": "full_voting"},
             {"type": "ib_pruning", "pi": 0.95},
             {"type": "ib_pruning", "pi": 0.9, "enabled": False},
             {"type": "full_averaging"},
             {"type": "ib_reg", "pi": 0.95, "delta": 1.0}]
    assert [type(m) for m in build_methods(specs, True, "classification")] == [
        SklearnRF, FullVoting, IBPruning]
    assert [type(m) for m in build_methods(specs, True, "regression")][:2] == [
        SklearnRFReg, FullAveraging]
    with pytest.raises(ValueError, match="duplicate method names"):
        build_methods([{"type": "glee", "pi": 0.98}, {"type": "glee", "pi": 0.98}])


def test_config_rejects_unknown_val_forest(load_config):
    with pytest.raises(ValueError, match="val_forest"):
        load_config('val_forest = "both"\n[forest]\nn_trees = 51\n')   # klucz w [benchmark]


def test_methods_for_forest_splits_by_calib_and_keeps_references():
    """Las na całej części uczącej: metody OOB i bez kalibracji; las bez zbioru walidacyjnego:
    metody z calib = "val". Odniesienia są przy obu lasach."""
    specs = [{"type": "full_voting"}, {"type": "ib_pruning", "pi": 0.95},
             {"type": "hyper", "pi": 0.98}, {"type": "hyper", "pi": 0.98, "calib": "val"},
             {"type": "margin", "k": 0.0, "calib": "val"}, {"type": "glee", "pi": 0.98}]
    full = [m.name for m in methods_for_forest(build_methods(specs), "train")]
    no_val = [m.name for m in methods_for_forest(build_methods(specs), "train_no_val")]
    assert full == ["rf_sklearn", "full_voting", "IB_pi95", "HYPER_pi98", "GLEE_pi98_rand"]
    assert no_val == ["rf_sklearn", "full_voting", "HYPER_pi98_val", "MARGIN_k0_val"]
    with pytest.raises(ValueError, match="forest_data"):
        methods_for_forest([], "val")


@pytest.mark.parametrize("path", [ROOT / "config.toml", *sorted((ROOT / "configs").glob("*.toml"))],
                         ids=lambda p: p.name)
def test_repository_configs_build(path):
    """Każdy blok [[methods]] plików z repozytorium (także enabled = false) daje się zbudować:
    literówka w nazwie parametru albo zmiana konstruktora wyszłaby dopiero w środku długiego
    benchmarku."""
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    specs = cfg.get("methods", [])
    for s in specs:
        build_method(s)
    for task in {METHOD_TYPES[s["type"]].task for s in specs}:
        assert build_methods(specs, cfg["benchmark"]["sklearn_soft_voting"], task)


# ---------------------------------------------------------------------------------------
# Benchmark i plik wyników (benchmark.py, storage.py, suite.py)
# ---------------------------------------------------------------------------------------

def test_benchmark_to_frame_layout_and_release(binary):
    m = ForestMethods(binary.rf, X_train=binary.X_train, y_train=binary.y_train)
    b = Benchmark(m, binary.X_test, binary.y_test, metadata={"dataset": "d", "seed": 1},
                  n_online=10)
    m.add_method(IBPruning(pi=0.95))                # metoda dodana po utworzeniu benchmarku
    b.run(["batch", "online"]).release()
    with pytest.raises(RuntimeError, match="release"):
        b.run(["batch"])
    df = b.to_frame()                               # wyniki zostają po release()
    assert len(df) == 2 * 3
    assert list(df["method"].unique()) == ["rf_sklearn", "full_voting", "IB_pi95"]
    batch = df[df["mode"] == "batch"].iloc[0]
    online = df[df["mode"] == "online"].iloc[0]
    assert len(batch["y_true"]) == len(binary.y_test)
    assert len(online["y_true"]) == len(online["y_pred"]) == len(online["n_used"]) == 10
    assert df.loc[df["method"] == "IB_pi95", "pi"].iloc[0] == 0.95
    assert df.loc[df["method"] == "full_voting", "pi"].isna().all()
    assert "methods" not in df.columns              # listy metadanych nie trafiają do pliku
    assert {"dataset", "seed", "T", "l", "task", "n_test", "date"} <= set(df.columns)


def frame(seed=1, methods=("full_voting", "IB_pi98"), mode="batch", date="2026-01-01",
          time_s=1.0, **settings):
    """Ramka w układzie Benchmark.to_frame()."""
    return pd.DataFrame([
        {"dataset": "d", "seed": seed, "T": 51, "task": "classification", **settings,
         "date": date, "mode": mode, "method": m, "pi": None, "delta": None, "time_s": time_s,
         "y_true": np.array([0, 1]), "y_pred": np.array([0, 1]), "n_used": np.array([51, 51])}
        for m in methods])


def test_store_runs_replaces_only_computed_methods_and_appends_other_settings(tmp_path):
    path = tmp_path / "r.parquet"
    store_runs(path, [frame(time_s=1.0, max_depth=5)])
    # to samo ustawienie, inna data, tylko jedna metoda: zastępuje tylko ją
    store_runs(path, [frame(methods=("IB_pi98",), date="2026-02-02", time_s=2.0,
                            max_depth=5)])
    by_method = pd.read_parquet(path).set_index("method")
    assert by_method.loc["IB_pi98", "time_s"] == 2.0
    assert by_method.loc["full_voting", "time_s"] == 1.0
    # inne ustawienia, seed albo tryb: dopisane obok
    store_runs(path, [frame(max_depth=None), frame(seed=2, max_depth=5),
                      frame(mode="online", max_depth=5)])
    assert len(pd.read_parquet(path)) == 8
    assert [p.name for p in tmp_path.iterdir()] == ["r.parquet"]   # bez pliku .tmp


def test_store_runs_missing_column_in_old_rows_counts_as_none(tmp_path):
    path = tmp_path / "r.parquet"
    store_runs(path, [frame()])                     # starszy przebieg bez val_size
    store_runs(path, [frame(val_size=None, time_s=3.0)])
    table = pd.read_parquet(path)
    assert len(table) == 2 and (table["time_s"] == 3.0).all()
    # inna wartość: dopisany obok, z ostrzeżeniem o wierszach bez tej kolumny (starszy plik)
    with pytest.warns(UserWarning, match=r"without run columns \['val_size'\]"):
        store_runs(path, [frame(val_size=0.1)])
    assert len(pd.read_parquet(path)) == 4


def test_store_runs_ignores_provenance_in_identity(tmp_path):
    # ten sam przebieg z innego configu i commita zastępuje zapisany, bez ostrzeżenia
    path = tmp_path / "r.parquet"
    store_runs(path, [frame(config="config.toml", git_rev="aaa", test_size=0.3)])
    store_runs(path, [frame(config="configs/x.toml", git_rev="bbb", test_size=0.3, time_s=2.0)])
    table = pd.read_parquet(path)
    assert len(table) == 2 and (table["git_rev"] == "bbb").all()
    assert "git_rev" not in run_columns(table) and "config" not in run_columns(table)
    store_runs(path, [frame(test_size=0.2)])        # inny podział: osobny przebieg
    assert len(pd.read_parquet(path)) == 4


def test_stored_runs_matches_identity_built_before_training(tmp_path, binary):
    """--resume składa tożsamość przebiegu z metadanych i run_settings przed treningiem lasu;
    musi się zgadzać z tym, co Benchmark zapisuje do pliku."""
    meta = {"dataset": "d", "seed": 1, "max_depth": None, "test_size": 0.3,
            "config": "configs/a.toml", "git_rev": "abc"}
    m = ForestMethods(binary.rf, X_train=binary.X_train, y_train=binary.y_train)
    b = Benchmark(m, binary.X_test, binary.y_test, metadata=meta, n_online=10_000)
    store_runs(tmp_path / "r.parquet", [b.run(["batch"]).release().to_frame()])
    stored = StoredRuns(tmp_path / "r.parquet")
    run = {**meta, **run_settings("classification", m.T, len(np.unique(binary.y_train)),
                                  len(binary.X_test), 10_000, 1)}
    assert stored.has(run, "batch", "full_voting") and stored.has(run, "batch", "rf_sklearn")
    assert not stored.has(run, "online", "full_voting")             # inny scenariusz
    assert not stored.has(run, "batch", "IB_pi95")                  # metoda spoza pliku
    assert not stored.has({**run, "seed": 2}, "batch", "full_voting")
    assert not stored.has({**run, "val_size": 0.1}, "batch", "full_voting")  # nowa kolumna
    # pochodzenie (config, git_rev) nie należy do tożsamości, jak w store_runs
    assert stored.has({**run, "git_rev": "zzz", "config": "x"}, "batch", "full_voting")
    assert len(StoredRuns(tmp_path / "missing.parquet")) == 0


def test_code_version_and_dataset_ids(tmp_path):
    rev = code_version(ROOT)
    assert rev is None or len(rev.removesuffix("-dirty")) == 12
    assert code_version(tmp_path) is None           # nie repozytorium
    f = DATA_DIR / "generated" / "binary" / "x.parquet"
    assert dataset_path(f) == "generated/binary/x.parquet"
    assert dataset_path(tmp_path / "y.parquet") == (tmp_path / "y.parquet").resolve().as_posix()
    data = tmp_path / "d.parquet"
    pd.DataFrame({"f0": [1.0], "year": [2020], "target": [0]}).to_parquet(data)
    assert dropped_columns(data, ["year", "CO"]) == ["year"]


class FakeBenchmark:
    def __init__(self, seed, time_s=1.0):
        self.seed, self.time_s = seed, time_s

    def to_frame(self):
        return frame(seed=self.seed, time_s=self.time_s)


def test_suite_writes_parts_and_merges_once(tmp_path, monkeypatch):
    calls = {"n": 0}
    real = suite_module.store_runs

    def counting(path, frames):
        calls["n"] += 1
        return real(path, frames)

    monkeypatch.setattr(suite_module, "store_runs", counting)
    s = BenchmarkSuite(tmp_path / "r.parquet")
    for seed, time_s in ((1, 1.0), (2, 1.0), (1, 5.0)):     # seed 1 drugi raz: późniejszy wygrywa
        s.add(FakeBenchmark(seed, time_s))
    assert calls["n"] == 0 and not s.out_file.exists() and len(s.parts()) == 3
    s.save()
    assert calls["n"] == 1 and len(s) == 3
    table = pd.read_parquet(s.out_file)
    assert len(table) == 4
    assert (table.loc[table["seed"] == 1, "time_s"] == 5.0).all()
    assert [p.name for p in tmp_path.iterdir()] == ["r.parquet"]   # części usunięte


def test_suite_keeps_parts_when_merge_fails_and_merges_them_later(tmp_path, monkeypatch, capsys):
    real = suite_module.store_runs

    def locked(path, frames):
        raise PermissionError("file locked")

    monkeypatch.setattr(suite_module, "store_runs", locked)
    s = BenchmarkSuite(tmp_path / "r.parquet")
    s.add(FakeBenchmark(1))
    with pytest.raises(PermissionError):
        s.save()
    assert len(s.parts()) == 1                      # przebieg nie zginął
    monkeypatch.setattr(suite_module, "store_runs", real)
    s2 = BenchmarkSuite(tmp_path / "r.parquet")     # następne uruchomienie scala części
    assert "merging 1 runs" in capsys.readouterr().out
    assert not s2.parts() and list(pd.read_parquet(s2.out_file)["seed"].unique()) == [1]


def test_suite_retries_failed_part_write(tmp_path, monkeypatch, capsys):
    calls = {"n": 0}
    real = pd.DataFrame.to_parquet

    def flaky(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("disk busy")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", flaky)
    s = BenchmarkSuite(tmp_path / "r.parquet")
    s.add(FakeBenchmark(1))                         # zapis części się nie udał, benchmark trwa
    assert "run not written" in capsys.readouterr().out
    s.add(FakeBenchmark(2))                         # zaległy przebieg zapisany razem z nowym
    assert len(s.parts()) == 2
    s.save()
    assert sorted(pd.read_parquet(s.out_file)["seed"].unique()) == [1, 2]


def test_end_to_end_benchmark_to_file(tmp_path, binary, regression):
    """Benchmark -> plik Parquet dla klasyfikacji i regresji (także regresja online:
    predict_one bez głosów w ForestMethods)."""
    # jeden plik na zadanie, jak w docs/Formaty danych.md (etykiety-napisy i liczby nie dzielą
    # kolumny)
    paths = []
    for seed, case, extra in ((1, binary, [IBPruning(pi=0.95), Glee(pi=0.95)]),
                              (2, regression, [IBRegression(delta_std=0.1)])):
        m = ForestMethods(case.rf, X_train=case.X_train, y_train=case.y_train)
        for method in extra:
            m.add_method(method)
        b = Benchmark(m, case.X_test, case.y_test, metadata={"dataset": "d", "seed": seed},
                      n_online=15).run(["batch", "online"])
        paths.append(store_runs(tmp_path / f"{seed}.parquet", [b.release().to_frame()]))
    raw = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    assert len(raw) == 2 * 4 + 2 * 3
    full = raw[raw["method"].isin(["full_voting", "full_averaging"])]
    assert all((np.asarray(n) == t).all() for n, t in zip(full["n_used"], full["T"]))
    ib = raw[raw["method"] == "IB_pi95"]
    assert all(np.mean(n) < t for n, t in zip(ib["n_used"], ib["T"]))
    assert (raw.loc[raw["mode"] == "online", "y_pred"].map(len) == 15).all()
    reg = raw[raw["task"] == "regression"]
    assert all(np.asarray(y).dtype.kind == "f" for y in reg["y_pred"])
