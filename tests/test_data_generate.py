"""Skrypty danych (quick_inference.datasets) bez sieci: ziarna zbiorów syntetycznych i wspólne
przygotowanie zbiorów rzeczywistych (prepare) na małych ramkach."""
import numpy as np
import pandas as pd

from quick_inference.datasets import generate as gd
from quick_inference.datasets.download import MIN_CLASS_ROWS, REGISTRY, RealDataset, prepare


def names() -> list[str]:
    return [name for _, datasets, _ in gd.GENERATORS for name in datasets]


def test_dataset_seed_is_fixed_and_distinct(monkeypatch):
    seeds = [gd.dataset_seed(n) for n in names()]
    assert len(set(seeds)) == len(seeds)
    assert all(0 <= s < 2**32 for s in seeds)
    assert seeds == [gd.dataset_seed(n) for n in names()]
    # wartości dla SEED = 1: crc32, a nie hash(), więc nie zależą od uruchomienia Pythona
    monkeypatch.setattr(gd, "SEED", 1)
    assert gd.dataset_seed("binary_small") == 3354236740
    assert gd.dataset_seed("outliers") == 2664942125
    monkeypatch.setattr(gd, "SEED", 2)
    assert gd.dataset_seed("outliers") != 2664942125


def test_sanity_datasets_leave_task_folders():
    assert gd.SANITY <= set(names())
    tasks = pd.Series([task for _, d, task in gd.GENERATORS for n in d if n not in gd.SANITY])
    assert tasks.value_counts().to_dict() == {"binary": 8, "multiclass": 9, "regression": 6}


def test_registry():
    assert len({s.name for s in REGISTRY}) == len(REGISTRY) == 29
    tasks = pd.Series([s.task for s in REGISTRY]).value_counts().to_dict()
    assert tasks == {"binary": 11, "multiclass": 8, "regression": 10}
    assert all(s.doi.startswith("10.24432/") for s in REGISTRY)


def classification(counts: dict, **kw) -> tuple[pd.DataFrame, RealDataset]:
    """Ramka z kolumnami id (kolejność wierszy), x (liczbowa), cat (kategoryczna) i y
    (etykiety z counts, przemieszane) oraz spec klasyfikacji z celem y."""
    rng = np.random.default_rng(0)
    y = rng.permutation(np.repeat(list(counts), list(counts.values())))
    n = len(y)
    df = pd.DataFrame({"id": np.arange(n), "x": rng.normal(size=n),
                       "cat": rng.choice(["a", "b"], size=n), "y": y})
    return df, RealDataset("test", "multiclass", 0, "10.24432/TEST", "y", **kw)


def test_prepare_drops_columns_and_normalizes_labels():
    df, spec = classification({" >50K.": 150, ">50K": 150, "<=50K": 150, "<=50K. ": 150},
                              drop=("cat",))
    out, info = prepare(df, spec, seed=0)
    assert "cat" not in out.columns
    assert info["label_map"] == {"<=50K": 0, ">50K": 1}
    assert out["y"].value_counts().to_dict() == {0: 300, 1: 300}
    assert info["n_classes"] == 2 and info["rows_raw"] == info["rows"] == 600
    assert any("cat" in c for c in info["changes"])


def test_prepare_encodes_sorted_labels_and_drops_small_classes():
    df, spec = classification({"c": 300, "a": 200, "b": MIN_CLASS_ROWS - 1, "d": MIN_CLASS_ROWS})
    out, info = prepare(df, spec, seed=0)
    assert info["label_map"] == {"a": 0, "c": 1, "d": 2}       # b ma za mało wierszy
    assert out["y"].value_counts().sort_index().to_dict() == {0: 200, 1: 300, 2: MIN_CLASS_ROWS}
    expected = df.loc[df["y"] != "b", "y"].map(lambda v: info["label_map"][v])
    np.testing.assert_array_equal(out["y"], expected)          # kolejność wierszy zachowana
    assert info["rows"] == len(out) == 600


def test_prepare_bool_to_int():
    df, spec = classification({False: 200, True: 100})
    df["flag"] = df["x"] > 0
    out, info = prepare(df, spec, seed=0)
    assert out["flag"].dtype.kind == "i" and out["y"].dtype.kind == "i"
    assert info["label_map"] == {"0": 0, "1": 1}
    np.testing.assert_array_equal(out["y"], df["y"].astype(int))


def test_prepare_stratified_trim():
    counts = {10: 600, 3: 300, 7: 150}
    df, spec = classification(counts, max_rows=300)
    out, info = prepare(df, spec, seed=1)
    assert len(out) == info["rows"] == 300 and info["rows_raw"] == 1050
    got = out["y"].value_counts().to_dict()
    for label, code in info["label_map"].items():
        assert abs(got[code] - counts[int(label)] * 300 / 1050) <= 1
    assert out["id"].is_monotonic_increasing                  # kolejność z pliku
    again, _ = prepare(df, spec, seed=1)
    other, _ = prepare(df, spec, seed=2)
    pd.testing.assert_frame_equal(out, again)
    assert not out["id"].equals(other["id"])


def test_prepare_numeric_vs_categorical_nan():
    df, spec = classification({"a": 200, "b": 200})
    df.loc[[0, 1, 2], "x"] = np.nan                            # cecha liczbowa: wiersz usunięty
    df.loc[[3, 4, 5, 6], "cat"] = np.nan                       # kategoryczna: zostaje (kod -1)
    df.loc[[7, 8], "y"] = np.nan                               # cel: wiersz usunięty
    out, info = prepare(df, spec, seed=0)
    assert info["rows"] == len(out) == 400 - 5
    assert out["x"].notna().all()
    assert out["cat"].isna().sum() == 4
    assert not out["id"].isin([0, 1, 2, 7, 8]).any()


def test_prepare_regression_trim_and_target_fn():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"id": np.arange(500), "x": rng.normal(size=500),
                       "y": rng.integers(0, 1000, size=500)})
    spec = RealDataset("test", "regression", 0, "10.24432/TEST", "y", target_fn=np.log1p,
                       max_rows=100)
    out, info = prepare(df, spec, seed=0)
    assert len(out) == 100 and info["n_classes"] is None and info["label_map"] == {}
    assert out["id"].is_monotonic_increasing                  # kolejność z pliku
    np.testing.assert_allclose(out["y"], np.log1p(df.loc[out["id"], "y"].to_numpy()))
    assert any("log1p" in c for c in info["changes"])
