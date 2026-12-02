"""Parametry konstruktorów, rejestr metod, nazwy i params_json (docs/Testy.md).

Wartości oczekiwane: dozwolone zakresy z docs/Konfiguracja.md, nazwy z przykładów
w docs/Konfiguracja.md i docs/metody/, słowniki parametrów z sygnatur konstruktorów.
Nazwa metody i params_json to tożsamość wiersza w pliku wyników (--resume zastępuje wiersze
po nazwie), więc ich cicha zmiana osieraca stare wyniki."""
import json
from pathlib import Path

import numpy as np
import pytest

from quick_inference import (METHOD_TYPES, FullAveraging, FullVoting, Glee, GleeRegression,
                             Hyper, IBPruning, IBRegression, MarginEarlyStop, MarginPi,
                             MarginWorstCase, Own, OwnRegression, SklearnRF, SklearnRFReg,
                             build_method, method_params, method_type, params_json)

INVALID = {
    "pi=0": lambda: Hyper(pi=0),
    "pi>1": lambda: Hyper(pi=1.5),
    "glee pi=0.5": lambda: Glee(pi=0.5),
    "own pi>1": lambda: Own(pi=1.01),
    "marginpi pi=0": lambda: MarginPi(pi=0),
    "reg pi=0": lambda: IBRegression(pi=0, delta=1.0),
    "order typo": lambda: IBPruning(pi=0.95, order="randon"),
    "glee order": lambda: Glee(order="sorted"),
    "multiclass=1": lambda: IBPruning(pi=0.95, multiclass=1),
    "multiclass=True": lambda: IBPruning(pi=0.95, multiclass=True),
    "multiclass str": lambda: Hyper(multiclass="three"),
    "hyper calib": lambda: Hyper(calib="test"),
    "margin calib": lambda: MarginEarlyStop(calib="test"),
    "soft+exact": lambda: Glee(voting="soft", interval="exact"),
    "interval": lambda: Glee(interval="wilson"),
    "voting": lambda: Glee(voting="avg"),
    "min_votes=0": lambda: Glee(min_votes=0),
    "wc quantile+k": lambda: MarginWorstCase(k=1.0),
    "wc normal+pi": lambda: MarginWorstCase(rule="normal", pi=0.9),
    "wc rule": lambda: MarginWorstCase(rule="median"),
    "ranking": lambda: MarginEarlyStop(ranking="gini"),
    "lam>1": lambda: Own(lam=1.5),
    "lam<0": lambda: Own(lam=-0.1),
    "pi_glee": lambda: Own(glee=True, pi_glee=0.4),
    "rivals with full": lambda: Hyper(rivals="identified"),
    "rivals": lambda: Hyper(multiclass=2, rivals="named"),
    "smooth_mode": lambda: Hyper(smooth_mode="median"),
    "prior_balance": lambda: Hyper(prior_balance="yes"),
    "ib without pi": lambda: IBPruning(),
    "no tolerance": lambda: IBRegression(),
    "two tolerances": lambda: IBRegression(delta=1.0, delta_std=0.1),
    "delta=0": lambda: IBRegression(delta=0.0),
    "delta<0": lambda: GleeRegression(delta=-1.0),
    "t_min=0": lambda: IBRegression(delta=1.0, t_min=0),
    "calibrate": lambda: IBRegression(delta=1.0, calibrate="maybe"),
    "nu0<0": lambda: OwnRegression(delta=1.0, nu0=-1),
    "nu0 str": lambda: OwnRegression(delta=1.0, nu0="EB"),
}


@pytest.mark.parametrize("make", INVALID.values(), ids=INVALID.keys())
def test_invalid_params(make):
    """Literówka w configu nie może po cichu uruchomić innego wariantu."""
    with pytest.raises(ValueError):
        make()


def test_boundary_params_accepted():
    """Granice z dokumentacji: pi w (0, 1] (GLEE: (0.5, 1]), lam w [0, 1]; calibrate
    True / False to "oob" / "none"."""
    Hyper(pi=1.0)
    Glee(pi=0.5000001)
    Own(lam=0.0)
    Own(lam=1.0)
    assert IBRegression(delta=1.0, calibrate=True).calibrate == "oob"
    assert IBRegression(delta=1.0, calibrate=False).calibrate == "none"


NAMES = [
    (lambda: Glee(pi=0.98), "GLEE_pi98_rand"),
    (lambda: Glee(pi=0.98, order="fixed"), "GLEE_pi98"),
    (lambda: Glee(pi=0.98, interval="exact"), "GLEE_pi98_cp_rand"),
    (lambda: Glee(pi=0.98, voting="soft"), "GLEE_pi98_soft_rand"),
    (lambda: Hyper(pi=0.98), "HYPER_pi98"),
    (lambda: Hyper(pi=0.98, multiclass=2, smooth_mode="mass", calib="val", order="random"),
     "HYPER_pi98_top2_mass_val_rand"),
    (lambda: Hyper(pi=0.98, multiclass=3, rivals="identified"), "HYPER_pi98_top3_id"),
    (lambda: Hyper(pi=0.98, prior_balance="balanced"), "HYPER_pi98_bal"),
    (lambda: IBPruning(pi=0.98), "IB_pi98"),
    (lambda: IBPruning(pi=0.98, name="IB_moja_nazwa"), "IB_moja_nazwa"),
    (lambda: MarginEarlyStop(), "MARGIN_k0"),
    (lambda: MarginEarlyStop(calib="val"), "MARGIN_k0_val"),
    (lambda: MarginPi(), "MARGINPI_pi98"),
    (lambda: MarginPi(ranking="none"), "MARGINPI_pi98_norank"),
    (lambda: MarginWorstCase(), "MARGINWC_pi98"),
    (lambda: MarginWorstCase(rule="normal"), "MARGINWC_k2_norm"),
    (lambda: Own(pi=0.98), "OWN_lam0.5_pi98"),
    (lambda: Own(pi=0.98, glee=True), "OWN_lam0.5_pi98_glee"),
    (lambda: IBRegression(pi=0.98, delta_std=0.05), "IBREG_pi98_ds0.05"),
    (lambda: IBRegression(pi=0.98, delta_std=0.05, order="random"), "IBREG_pi98_ds0.05_rand"),
    (lambda: GleeRegression(pi=0.98, delta_std=0.05), "GLEEREG_pi98_ds0.05"),
    (lambda: OwnRegression(pi=0.98, delta_std=0.05), "OWNREG_nuEB_pi98_ds0.05"),
    (lambda: FullVoting(), "full_voting"),
    (lambda: FullAveraging(), "full_averaging"),
    (lambda: SklearnRF(), "rf_sklearn"),
    (lambda: SklearnRFReg(), "rf_sklearn"),
]


@pytest.mark.parametrize("make,expected", NAMES, ids=[n for _, n in NAMES])
def test_default_names(make, expected):
    """Nazwy z przykładów w dokumentacji (docs/Konfiguracja.md, docs/metody/)."""
    assert make().name == expected


SPECS = {
    "full_voting": ({}, FullVoting, {}),
    "ib_pruning": ({"pi": 0.95}, IBPruning, {"pi": 0.95}),
    "hyper": ({"pi": 0.9, "smooth": 3}, Hyper, {"pi": 0.9, "smooth": 3}),
    "glee": ({"pi": 0.95, "min_votes": 7}, Glee, {"pi": 0.95, "min_votes": 7}),
    "margin": ({"k": 1.5}, MarginEarlyStop, {"k": 1.5}),
    "margin_pi": ({"pi": 0.9}, MarginPi, {"pi": 0.9}),
    "margin_wc": ({"rule": "normal", "k": 1.0}, MarginWorstCase, {"rule": "normal", "k": 1.0}),
    "own": ({"pi": 0.95, "lam": 0.3}, Own, {"pi": 0.95, "lam": 0.3}),
    "full_averaging": ({}, FullAveraging, {}),
    "ib_reg": ({"delta": 2.0, "t_min": 5}, IBRegression, {"t_min": 5}),
    "glee_reg": ({"delta_std": 0.2}, GleeRegression, {"delta_std": 0.2}),
    "own_reg": ({"delta": 1.0, "nu0": 3}, OwnRegression, {"nu0_spec": 3}),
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


def test_build_method_errors():
    with pytest.raises(ValueError, match="unknown method type 'ib'"):
        build_method({"type": "ib", "pi": 0.95})
    with pytest.raises(ValueError, match="unknown method type None"):
        build_method({"pi": 0.95})
    with pytest.raises(ValueError, match="bad parameters for 'glee'"):
        build_method({"type": "glee", "p": 0.95})                     # literówka w kluczu


def test_method_type_outside_registry():
    assert method_type(SklearnRF()) == "rf_sklearn"
    assert method_type(SklearnRFReg()) == "rf_sklearn"

    class Custom(FullVoting):
        pass
    assert method_type(Custom()) == "Custom"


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


def test_params_json_values():
    """Ścieżka -> napis posix, tablica progów -> null (nie jest parametrem do porównań),
    krotka -> lista; klucze posortowane."""
    p = method_params(IBPruning(table=Path("T51_L2_pi95.npz")))
    assert p["table"] == "T51_L2_pi95.npz"
    assert method_params(IBPruning(threshold=np.zeros(26, dtype=int)))["threshold"] is None
    keys = list(json.loads(params_json(Hyper())))
    assert keys == sorted(keys)
