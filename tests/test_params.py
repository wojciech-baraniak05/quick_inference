"""Rejestr metod i params_json (docs/Testy.md).

Wartości oczekiwane: słowniki parametrów z sygnatur konstruktorów. Typ metody i params_json
to tożsamość wiersza w pliku wyników (--resume zastępuje wiersze po niej), więc ich cicha
zmiana osieraca stare wyniki."""
import json

import numpy as np
import pytest

from quick_inference import (METHOD_TYPES, FullAveraging, FullVoting, Glee, GleeRegression,
                             Hyper, IBPruning, MarginEarlyStop, MarginPi,
                             MarginWorstCase, Own, OwnRegression, SoftmaxStop, build_method,
                             method_type, params_json)

SPECS = {
    "full_voting": ({}, FullVoting, {}),
    "ib_pruning": ({"pi": 0.95}, IBPruning, {"pi": 0.95}),
    "hyper": ({"pi": 0.9, "smooth": 3}, Hyper, {"pi": 0.9, "smooth": 3}),
    "glee": ({"pi": 0.95, "min_votes": 7}, Glee, {"pi": 0.95, "min_votes": 7}),
    "margin": ({"k": 1.5}, MarginEarlyStop, {"k": 1.5}),
    "margin_pi": ({"pi": 0.9}, MarginPi, {"pi": 0.9}),
    "margin_wc": ({"rule": "normal", "k": 1.0}, MarginWorstCase, {"rule": "normal", "k": 1.0}),
    "own": ({"pi": 0.95, "lam": 0.3}, Own, {"pi": 0.95, "lam": 0.3}),
    "softmax": ({"pi": 0.9, "beta": 2.0}, SoftmaxStop, {"pi": 0.9, "beta": 2.0}),
    "full_averaging": ({}, FullAveraging, {}),
    "glee_reg": ({"delta_std": 0.2}, GleeRegression, {"delta_std": 0.2}),
    "own_reg": ({"delta": 1.0, "t_oob": 3}, OwnRegression, {"t_oob": 3.0}),
}


def test_registry_covers_specs():
    """Każdy klucz rejestru ma tu przypadek (nowa metoda w rejestrze wymaga dopisania)."""
    assert set(SPECS) == set(METHOD_TYPES)


@pytest.mark.parametrize("key", SPECS)
def test_build_method(key):
    spec, cls, attrs = SPECS[key]
    method = build_method({"type": key, "enabled": False, **spec})    # enabled pomijane
    assert type(method) is cls
    for attr, value in attrs.items():
        assert getattr(method, attr) == value
    assert method_type(method) == key


def test_params_json_identity():
    """Te same parametry podane różnie (pozycyjnie / nazwą, domyślne jawnie / pominięte,
    skalar numpy / float) dają ten sam napis; nazwa metody do niego nie należy."""
    variants = [IBPruning(None, 0.95), IBPruning(pi=0.95),
                IBPruning(pi=np.float64(0.95), order="fixed", multiclass="full"),
                IBPruning(pi=0.95, name="other_name")]
    assert len({params_json(m) for m in variants}) == 1
    assert json.loads(params_json(variants[0])) == {
        "threshold": None, "pi": 0.95, "table": None, "order": "fixed", "seed": None,
        "multiclass": "full"}
    assert params_json(Glee()) == params_json(Glee(pi=0.99))
