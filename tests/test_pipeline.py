"""Wszystko wokół metod: config.py, rejestr metod, Benchmark, plik wyników (storage.py,
suite.py), metryki i porównanie przy tej samej zgodności (analysis/)."""
import importlib
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarking import (DATA_DIR, Benchmark, BenchmarkSuite, ForestMethods, StoredRuns,
                          can_stratify, code_version, dataset_path, dropped_columns,
                          make_splits, run_columns, run_settings, store_runs, val_split)
from benchmarking import suite as suite_module
from methods import (METHOD_TYPES, FullAveraging, FullVoting, Glee, IBPruning, IBRegression,
                     SklearnRF, SklearnRFReg, build_method, build_methods, methods_for_forest)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

from metrics import compute_metrics, method_metrics  # noqa: E402
from tradeoff import at_agreement, cost_at, method_family  # noqa: E402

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
def import_config(monkeypatch):
    """Świeży import config z QI_CONFIG wskazującym podany plik; po teście moduł config
    wraca do stanu sprzed."""
    saved = sys.modules.get("config")

    def load(path: Path):
        monkeypatch.setenv("QI_CONFIG", str(path))
        sys.modules.pop("config", None)
        return importlib.import_module("config")

    yield load
    if saved is None:
        sys.modules.pop("config", None)
    else:
        sys.modules["config"] = saved


@pytest.fixture
def load_config(import_config, tmp_path):
    """Jak import_config, ale z pliku o treści BASE_CONFIG + text."""
    def load(text: str):
        path = tmp_path / "cfg.toml"
        path.write_text(BASE_CONFIG + text, encoding="utf-8")
        return import_config(path)

    return load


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


def test_config_folds_set_test_share_and_limit_val_size(load_config):
    cfg = load_config("[forest]\nn_trees = 51\n")
    assert cfg.FOLDS == 0 and cfg.TEST_SIZE == 0.3              # domyślnie podział train/test
    cfg = load_config("folds = 5\nval_size = 0.1\n[forest]\nn_trees = 51\n")
    assert cfg.FOLDS == 5 and cfg.TEST_SIZE == pytest.approx(0.2)  # test_size ignorowane
    for bad in ("folds = 1", "folds = -2", "folds = true", "folds = 2.5"):
        with pytest.raises(ValueError, match="folds must be"):
            load_config(f"{bad}\n[forest]\nn_trees = 51\n")
    # val_size < 1 - udział testu: przy 2-fold test to połowa zbioru
    with pytest.raises(ValueError, match="val_size"):
        load_config("folds = 2\nval_size = 0.5\n[forest]\nn_trees = 51\n")
    with pytest.raises(ValueError, match="val_size"):
        load_config("val_size = 0.7\n[forest]\nn_trees = 51\n")


# ---------------------------------------------------------------------------------------
# podziały (data.py)
# ---------------------------------------------------------------------------------------

Y_SPLIT = np.array([0] * 300 + [1] * 90 + [2] * 10)     # klasy 75% / 22,5% / 2,5%


def test_make_splits_cross_validation_tests_every_sample_once_and_stratifies():
    for seed in (1, 2):
        splits = list(make_splits(Y_SPLIT, seed, folds=5, stratified=True))
        assert [fold for fold, _, _ in splits] == list(range(5))
        tested = np.concatenate([test for _, _, test in splits])
        np.testing.assert_array_equal(np.sort(tested), np.arange(len(Y_SPLIT)))  # raz każda
        for _, train, test in splits:
            assert len(np.intersect1d(train, test)) == 0
            assert len(train) + len(test) == len(Y_SPLIT)
            # proporcje klas w foldzie: 60 / 18 / 2 próbek
            np.testing.assert_array_equal(np.bincount(Y_SPLIT[test], minlength=3), [60, 18, 2])
            assert not np.all(np.diff(test) > 0)        # permutowane, nie posortowane
    first = list(make_splits(Y_SPLIT, 1, folds=5, stratified=True))
    again = list(make_splits(Y_SPLIT, 1, folds=5, stratified=True))
    for (_, a_tr, a_te), (_, b_tr, b_te) in zip(first, again):
        np.testing.assert_array_equal(a_te, b_te)       # deterministyczne dla seeda
        np.testing.assert_array_equal(a_tr, b_tr)
    other = list(make_splits(Y_SPLIT, 2, folds=5, stratified=True))
    assert not np.array_equal(first[0][2], other[0][2])  # inny seed, inne foldy


def test_make_splits_train_test_split_is_stratified_when_asked():
    [(fold, train, test)] = make_splits(Y_SPLIT, 3, folds=0, test_size=0.25, stratified=True)
    assert fold == 0 and len(test) == 100 and len(train) == 300
    # oczekiwane 75 / 22,5 / 2,5 próbki klas
    assert np.abs(np.bincount(Y_SPLIT[test], minlength=3) - [75, 22.5, 2.5]).max() <= 1
    # regresja: bez stratyfikacji, ten sam podział idx
    [(_, train_r, test_r)] = make_splits(np.linspace(0, 1, 400), 3, test_size=0.25)
    assert len(test_r) == 100 and len(np.intersect1d(train_r, test_r)) == 0


def test_can_stratify_and_val_split_inside_training_part():
    assert can_stratify(Y_SPLIT, "classification", folds=5)
    assert not can_stratify(Y_SPLIT, "classification", folds=20)    # klasa 2 ma 10 próbek
    assert not can_stratify(np.array([0, 0, 1]), "classification")  # klasa z jedną próbką
    assert not can_stratify(np.linspace(0, 1, 10), "regression")
    _, train, _ = next(make_splits(Y_SPLIT, 1, folds=5, stratified=True))
    fit, val = val_split(train, Y_SPLIT, val_size=0.1, test_size=0.2, seed=1, stratified=True)
    assert set(fit) | set(val) == set(train) and not set(fit) & set(val)
    assert len(val) == 40                               # 0.1 całego zbioru = 0.125 części uczącej
    np.testing.assert_array_equal(np.bincount(Y_SPLIT[val], minlength=3), [30, 9, 1])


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
def test_repository_configs_build(path, import_config):
    """Każdy blok [[methods]] plików z repozytorium (także enabled = false) daje się zbudować,
    a [benchmark] i [forest] przechodzą walidację config.py (folds, val_size, ...): literówka
    w nazwie parametru albo zmiana konstruktora wyszłaby dopiero w środku długiego
    benchmarku."""
    with path.open("rb") as f:
        cfg = tomllib.load(f)
    specs = cfg.get("methods", [])
    for s in specs:
        build_method(s)
    for task in {METHOD_TYPES[s["type"]].task for s in specs}:
        assert build_methods(specs, cfg["benchmark"]["sklearn_soft_voting"], task)
    loaded = import_config(path)
    assert loaded.FOLDS == cfg["benchmark"].get("folds", 0)


# ---------------------------------------------------------------------------------------
# ForestMethods (forest_methods.py)
# ---------------------------------------------------------------------------------------

def _random_order_methods(case, task):
    """Metody z order="random" i ForestMethods, który je dopasuje do lasu przypadku."""
    if task == "classification":
        methods = [Glee(pi=0.95), IBPruning(pi=0.95, order="random", seed=0)]
    else:
        methods = [IBRegression(pi=0.98, delta_std=0.05, order="random", seed=0)]
    return ForestMethods(case.rf, methods=methods, X_train=case.X_train, y_train=case.y_train)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_random_order_results_do_not_depend_on_repeats_or_modes(binary, regression, task):
    """ForestMethods.run cofa generator kolejności przed każdym pomiarem (reset_rng): wyniki
    order="random" są te same przy każdym n_repeats i niezależnie od wcześniejszych scenariuszy."""
    case = binary if task == "classification" else regression
    X = case.X_test[:60]
    once = _random_order_methods(case, task)
    Y1, N1, _ = once.run(X, "batch", n_repeats=1)
    Y3, N3, _ = _random_order_methods(case, task).run(X, "batch", n_repeats=3)
    np.testing.assert_array_equal(Y1, Y3)
    np.testing.assert_array_equal(N1, N3)
    # online po batchu (once) = online w świeżym ForestMethods, bez batcha
    Yo, No, _ = once.run(X, "online", n_repeats=2)
    Yo_fresh, No_fresh, _ = _random_order_methods(case, task).run(X, "online")
    np.testing.assert_array_equal(Yo, Yo_fresh)
    np.testing.assert_array_equal(No, No_fresh)


def test_reset_rng_repeats_the_first_draws(binary):
    method = Glee(pi=0.95).fit(binary.rf)           # order="random", seed=0
    first = method.predict_batch(binary.X_test)
    method.reset_rng()
    again = method.predict_batch(binary.X_test)
    np.testing.assert_array_equal(first[0], again[0])
    np.testing.assert_array_equal(first[1], again[1])
    # seed=None: reset wraca do stanu po fit(), choć ziarno było losowe
    unseeded = IBPruning(pi=0.95, order="random").fit(binary.rf)
    a = unseeded.predict_batch(binary.X_test)[1]
    unseeded.reset_rng()
    np.testing.assert_array_equal(a, unseeded.predict_batch(binary.X_test)[1])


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


def test_benchmark_stores_test_idx_aligned_with_y_true(binary):
    """test_idx to indeksy próbek w zbiorze, w kolejności y_true; online bierze ich początek."""
    X = np.vstack([binary.X_train, binary.X_test])
    y = np.concatenate([binary.y_train, binary.y_test])
    test_idx = np.random.default_rng(0).permutation(len(y))[:120]
    m = ForestMethods(binary.rf, X_train=binary.X_train, y_train=binary.y_train)
    b = Benchmark(m, X[test_idx], y[test_idx], metadata={"dataset": "d", "seed": 1, "fold": 3},
                  n_online=10, test_idx=test_idx)
    df = b.run(["batch", "online"]).release().to_frame()
    for _, row in df.iterrows():
        assert row["test_idx"].dtype == np.int32
        np.testing.assert_array_equal(y[row["test_idx"]], row["y_true"])
    assert {len(r) for r in df.loc[df["mode"] == "online", "test_idx"]} == {10}
    assert "test_idx" not in run_columns(df) and "fold" in run_columns(df)
    with pytest.raises(ValueError, match="test_idx"):
        Benchmark(m, X[test_idx], y[test_idx], test_idx=test_idx[:5])
    # bez test_idx kolumny nie ma (jak w starszych plikach)
    plain = Benchmark(m, X[test_idx], y[test_idx], n_online=10).run(["batch"]).to_frame()
    assert "test_idx" not in plain.columns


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


def test_store_runs_keeps_folds_apart_and_ignores_test_idx(tmp_path):
    path = tmp_path / "r.parquet"
    store_runs(path, [frame()])                     # starszy przebieg: bez folds i fold
    with pytest.warns(UserWarning, match=r"without run columns \['folds', 'fold'\]"):
        store_runs(path, [frame(folds=5, fold=0), frame(folds=5, fold=1)])
    assert len(pd.read_parquet(path)) == 6          # każdy fold to osobny przebieg
    # test_idx zmienia się w obrębie przebiegu, więc nie należy do jego tożsamości
    redo = frame(folds=5, fold=1, time_s=9.0).assign(test_idx=[np.array([7, 3])] * 2)
    store_runs(path, [redo])
    table = pd.read_parquet(path)
    assert len(table) == 6
    assert (table.loc[table["fold"] == 1, "time_s"] == 9.0).all()
    stored = StoredRuns(path)
    run = {"dataset": "d", "seed": 1, "T": 51, "task": "classification", "folds": 5}
    assert stored.has({**run, "fold": 1}, "batch", "IB_pi98")
    assert not stored.has({**run, "fold": 2}, "batch", "IB_pi98")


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


def test_store_runs_later_frame_wins_within_one_call(tmp_path):
    path = tmp_path / "r.parquet"
    store_runs(path, [frame(time_s=1.0), frame(seed=2), frame(methods=("IB_pi98",), time_s=7.0)])
    table = pd.read_parquet(path).set_index(["seed", "method"])
    assert len(table) == 4
    assert table.loc[(1, "IB_pi98"), "time_s"] == 7.0
    assert table.loc[(1, "full_voting"), "time_s"] == 1.0


# ---------------------------------------------------------------------------------------
# Metryki (analysis/metrics.py)
# ---------------------------------------------------------------------------------------

def test_method_metrics_classification():
    names = ["rf_sklearn", "full_voting", "IB"]
    y_true = np.array([0, 1, 1, 0])
    Y = np.array([[0, 1, 1, 0], [0, 1, 0, 0], [0, 1, 0, 1]])
    N = np.array([[10] * 4, [10] * 4, [2, 4, 6, 10]])
    m = method_metrics(names, y_true, Y, N, np.array([2.0, 4.0, 1.0]), 10, "classification")
    assert m.loc["IB", "accuracy"] == 0.5
    assert m.loc["IB", "agree_full"] == 0.75 and m.loc["IB", "agree_rf"] == 0.5
    assert m.loc["IB", "speedup_vs_full"] == 4.0 and m.loc["IB", "speedup_vs_rf"] == 2.0
    assert m.loc["IB", "trees_mean"] == 5.5 and m.loc["IB", "trees_frac"] == 0.55
    assert m.loc["IB", "trees_min"] == 2
    # klasa 0 pełnego lasu (próbki 0, 2, 3): zgodność 2/3, klasa 1: 1
    assert m.loc["IB", "agree_full_minclass"] == pytest.approx(2 / 3)
    assert m.loc["IB", "ms_per_sample"] == pytest.approx(250.0)
    # bez metody odniesienia nie ma kolumn porównania
    alone = method_metrics(["IB"], y_true, Y[2:], N[2:], np.ones(1), 10, "classification")
    assert not any(c.startswith(("agree_", "speedup_")) for c in alone.columns)


def test_method_metrics_regression_uses_method_delta():
    Y = np.array([[1.0, 2.0, 3.0], [1.5, 2.0, 4.0]])
    m = method_metrics(["full_averaging", "IBREG"], np.array([1.0, 2.0, 3.0]), Y,
                       np.full((2, 3), 10), np.ones(2), 10, "regression", {"IBREG": 0.6})
    assert m.loc["IBREG", "agree_full"] == pytest.approx(2 / 3)
    assert m.loc["IBREG", "mad_full"] == pytest.approx(0.5)
    assert m.loc["IBREG", "maxdiff_full"] == 1.0
    assert m.loc["full_averaging", "agree_full"] == 1.0          # bez delta: np.isclose


def raw_row(method, y_pred, n_used, seed=1, pi=None, **settings):
    """Wiersz pliku wyników z czterema próbkami."""
    return {"dataset": "d", "seed": seed, "T": 10, "task": "classification", **settings,
            "date": "x", "mode": "batch", "method": method, "pi": pi, "delta": None,
            "time_s": 1.0, "y_true": np.array([0, 1, 1, 0]), "y_pred": np.array(y_pred),
            "n_used": np.array(n_used)}


def test_compute_metrics_groups_runs_and_keeps_row_order():
    rows = [raw_row("full_voting", [0, 1, 1, 0], [10] * 4, seed=1),
            raw_row("full_voting", [1, 1, 1, 1], [10] * 4, seed=2),
            raw_row("IB", [0, 1, 1, 1], [3] * 4, seed=2, pi=0.9),
            raw_row("IB", [0, 1, 1, 0], [2] * 4, seed=1, pi=0.9),
            # kolumna, której starsze przebiegi nie mają (NaN), nie gubi grupy
            raw_row("full_voting", [0, 1, 1, 0], [10] * 4, seed=3, val_size=np.nan),
            raw_row("IB", [0, 0, 1, 0], [3] * 4, seed=3, val_size=np.nan)]
    m = compute_metrics(pd.DataFrame(rows, index=[10, 11, 12, 13, 14, 15]))
    assert list(m.index) == [10, 11, 12, 13, 14, 15]
    # agree_full w obrębie przebiegu (seed), a nie między przebiegami
    assert list(m["agree_full"]) == [1.0, 1.0, 0.75, 1.0, 1.0, 0.75]
    assert m.loc[12, "trees_mean"] == 3 and m.loc[13, "trees_mean"] == 2
    with pytest.raises(ValueError, match="same method twice"):
        compute_metrics(pd.DataFrame([rows[0], rows[0]]))


def test_end_to_end_file_to_metrics(tmp_path, binary, regression):
    """Benchmark -> plik Parquet -> metryki: odniesienia zgadzają się same ze sobą."""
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
    metrics = compute_metrics(pd.concat([pd.read_parquet(p) for p in paths],
                                        ignore_index=True))
    assert len(metrics) == 2 * 4 + 2 * 3
    full = metrics[metrics["method"].isin(["full_voting", "full_averaging"])]
    assert (full["agree_full"] == 1.0).all() and (full["trees_frac"] == 1.0).all()
    ib = metrics[metrics["method"] == "IB_pi95"]
    assert (ib["trees_frac"] < 1).all() and (ib["agree_full"] > 0.9).all()
    reg = metrics[metrics["task"] == "regression"]
    assert reg["accuracy"].isna().all() and reg["r2"].notna().all()


def test_method_family_strips_pi_and_k():
    assert method_family("IBREG_pi98_ds0.05_rand") == "IBREG_ds0.05_rand"
    assert method_family("OWN_lam0.5_pi99.5_glee") == "OWN_lam0.5_glee"
    assert method_family("MARGIN_k-0.5_val") == "MARGIN_val"
    assert method_family("MARGINWC_k2_norm") == "MARGINWC_norm"
    assert method_family("MARGINWC_pi98_val") == "MARGINWC_val"
    assert method_family("full_voting") is None


def test_cost_at_agreement_uses_frontier():
    # (0.96, 0.4) jest zdominowany przez (0.97, 0.3): krzywa to 0.95 -> 0.97 -> 0.99
    agree, cost = [0.95, 0.96, 0.97, 0.99], [0.1, 0.4, 0.3, 0.5]
    assert cost_at(0.96, agree, cost) == (pytest.approx(0.2), "interp")
    assert cost_at(0.98, agree, cost) == (pytest.approx(0.4), "interp")
    assert cost_at(0.90, agree, cost) == (0.1, "<=")
    value, status = cost_at(0.995, agree, cost)
    assert np.isnan(value) and status == "unreachable"


def test_at_agreement_averages_seeds_per_family():
    rows = [("d", seed, f"IB_pi{p}", a + 0.01 * seed, f, 1.0)
            for seed in (0, 1) for p, a, f in ((90, 0.94, 0.1), (99, 0.98, 0.3))]
    rows += [("d", 0, "full_voting", 1.0, 1.0, 1.0), ("d", 0, "MARGIN_k0", 0.97, 0.5, 2.0)]
    m = pd.DataFrame(rows, columns=["dataset", "seed", "method", "agree_full", "trees_frac",
                                    "ms_per_sample"]).assign(mode="batch")
    t = at_agreement(m, 0.965).set_index("family")
    assert list(t.index) == ["IB", "MARGIN"]
    # średnie po seedach: (0.945, 0.1) i (0.985, 0.3) -> połowa drogi
    assert t.loc["IB", "trees_frac"] == pytest.approx(0.2) and t.loc["IB", "n_points"] == 2
    assert t.loc["MARGIN", "status"] == "<=" and t.loc["MARGIN", "ms_per_sample"] == 2.0
