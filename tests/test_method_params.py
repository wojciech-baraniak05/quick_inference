"""Parametry metod w pliku wyników: kolumny method_type i params (methods.base.params_json),
expand_params i rodziny metod według parametrów (analysis/tradeoff.py)."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarking import Benchmark, ForestMethods, run_columns, store_runs
from benchmarking.storage import expand_params
from methods import (Glee, Hyper, IBPruning, build_method, build_methods, method_params,
                     method_type, params_json)
from methods.base import _json_value

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

from tradeoff import at_agreement, families, family_key  # noqa: E402


def test_params_include_defaults_and_ignore_name():
    m = Hyper(pi=0.98, name="anything")
    p = method_params(m)
    assert p["pi"] == 0.98 and p["n_prior"] == 20000 and p["order"] == "fixed"
    assert "name" not in p
    # kanoniczny JSON: kolejność argumentów nie zmienia napisu
    assert params_json(Hyper(order="random", pi=0.98)) == params_json(Hyper(pi=0.98,
                                                                            order="random"))
    assert json.loads(params_json(m)) == p


def test_params_survive_pickle_and_are_json_safe(tmp_path):
    assert _json_value(tmp_path / "t.npz") == (tmp_path / "t.npz").as_posix()
    assert _json_value(np.int64(3)) == 3 and _json_value((1, 2)) == [1, 2]
    assert method_params(IBPruning(threshold=np.array([[1, 2]])))["threshold"] is None
    m = Hyper(pi=0.98, order="random", seed=0)
    assert params_json(pickle.loads(pickle.dumps(m))) == params_json(m)


def test_method_type_is_registry_key():
    methods = build_methods([{"type": "hyper", "pi": 0.98}, {"type": "margin_wc", "k": 1.0,
                                                             "rule": "normal"}])
    assert [method_type(m) for m in methods] == ["rf_sklearn", "hyper", "margin_wc"]
    reg = build_methods([{"type": "ib_reg", "pi": 0.9, "delta": 0.1}], task="regression")
    assert [method_type(m) for m in reg] == ["rf_sklearn", "ib_reg"]


def test_results_file_has_method_type_and_params(tmp_path, binary):
    m = ForestMethods(binary.rf, X_train=binary.X_train, y_train=binary.y_train)
    m.add_method(Glee(pi=0.95, name="my_glee"))
    b = Benchmark(m, binary.X_test, binary.y_test, metadata={"dataset": "d", "seed": 1})
    path = store_runs(tmp_path / "r.parquet", [b.run(["batch"]).release().to_frame()])
    table = pd.read_parquet(path).set_index("method")
    assert table.loc["my_glee", "method_type"] == "glee"
    assert json.loads(table.loc["my_glee", "params"])["pi"] == 0.95
    assert table.loc["rf_sklearn", "params"] == "{}"
    # opis metody, nie kolumna przebiegu: tożsamość wiersza bez zmian
    assert not {"method_type", "params"} & set(run_columns(table.reset_index()))
    store_runs(path, [b.to_frame()])
    assert len(pd.read_parquet(path)) == len(table)


def test_expand_params_flattens_and_handles_missing():
    df = pd.DataFrame({"method": ["a", "b", "c"],
                       "params": [params_json(Hyper(pi=0.9)), None, "{}"]})
    out = expand_params(df)
    assert out.loc[0, "p_n_prior"] == 20000 and pd.isna(out.loc[1, "p_n_prior"])
    assert "p_n_prior" not in df
    assert list(expand_params(df.drop(columns="params")).columns) == ["method"]


def _rows(*methods, names=None):
    names = names or [m.name for m in methods]
    return pd.DataFrame({"method": names, "method_type": [method_type(m) for m in methods],
                         "params": [params_json(m) for m in methods]})


def test_family_key_groups_by_params_not_names():
    a, b = Hyper(pi=0.9, n_prior=1000), Hyper(pi=0.99, n_prior=1000)
    c = Hyper(pi=0.99)                      # inny n_prior: inna rodzina
    assert family_key(a.name, "hyper", params_json(a)) == \
        family_key(b.name, "hyper", params_json(b))
    assert family_key(c.name, "hyper", params_json(c)) != \
        family_key(a.name, "hyper", params_json(a))
    # odniesienie bez pi / k: brak rodziny; brak params: rodzina z nazwy
    assert family_key("full_voting", "full_voting", "{}") is None
    assert family_key("IB_pi98_rand", None, None) == "IB_rand"
    # nazwy wyglądają tak samo (HYPER_pi..), parametry różne: dwie rodziny o różnych nazwach
    fam = families(_rows(a, b, c, names=["HYPER_pi90", "HYPER_pi99", "HYPER_pi95"]))
    assert fam[0] == fam[1] == "HYPER" and fam[2] == "HYPER~2"


def test_at_agreement_uses_params_families():
    a, b = build_method({"type": "ib_pruning", "pi": 0.9}), build_method(
        {"type": "ib_pruning", "pi": 0.99})
    m = _rows(a, b, names=["first", "second"]).assign(   # nazwy bez _pi: rodzina z typu
        dataset="d", mode="batch", agree_full=[0.94, 0.98], trees_frac=[0.1, 0.3])
    t = at_agreement(m, 0.96, costs=("trees_frac",)).set_index("family")
    assert list(t.index) == ["ib_pruning"] and t.loc["ib_pruning", "n_points"] == 2
