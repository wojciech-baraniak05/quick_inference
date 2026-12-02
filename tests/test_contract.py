"""Kontrakt wejścia i wyjścia wspólny dla wszystkich metod (docs/Testy.md).

Każda metoda jest tu opisana jedną fabryką; dodanie fabryki nowej metody uruchamia dla niej
wszystkie sprawdzenia poniżej. Te testy sprawdzają kształt, typy i walidację wejścia,
a poprawność wartości sprawdzają testy z odniesieniem w plikach poszczególnych metod.
test_online_equals_batch jest testem spójności (dwie ścieżki kodu biblioteki), a nie
odniesieniem."""
import numpy as np
import pandas as pd
import pytest

from quick_inference import (FullAveraging, FullVoting, Glee, GleeRegression, Hyper, IBPruning,
                             IBRegression, MarginEarlyStop, MarginPi, MarginWorstCase, Own,
                             OwnRegression, SklearnRF, SklearnRFReg)

from conftest import T

# nazwa -> (konstruktor, zbiory, na których jest sprawdzana)
CLASSIFICATION = {
    "full_voting": (lambda: FullVoting(), ("binary", "three")),
    "rf_sklearn": (lambda: SklearnRF(), ("binary", "three")),
    "ib": (lambda: IBPruning(pi=0.95), ("binary", "three")),
    "ib_top2": (lambda: IBPruning(pi=0.95, multiclass=2), ("binary", "three")),
    "ib_rand": (lambda: IBPruning(pi=0.95, order="random", seed=0), ("binary",)),
    "ib_shuf": (lambda: IBPruning(pi=0.95, order="shuffled", seed=0), ("binary",)),
    "hyper": (lambda: Hyper(pi=0.95), ("binary", "three")),
    "hyper_val": (lambda: Hyper(pi=0.95, calib="val"), ("binary", "three")),
    "hyper_top2": (lambda: Hyper(pi=0.95, multiclass=2), ("three",)),
    "hyper_top2_id": (lambda: Hyper(pi=0.95, multiclass=2, rivals="identified"), ("three",)),
    "hyper_mass_bal": (lambda: Hyper(pi=0.95, smooth_mode="mass", prior_balance="balanced"),
                       ("three",)),
    "glee": (lambda: Glee(pi=0.95), ("binary", "three")),
    "glee_fixed": (lambda: Glee(pi=0.95, order="fixed"), ("binary",)),
    "glee_soft": (lambda: Glee(pi=0.95, voting="soft"), ("binary", "three")),
    "glee_soft_fixed": (lambda: Glee(pi=0.95, voting="soft", order="fixed"), ("three",)),
    "glee_exact": (lambda: Glee(pi=0.95, interval="exact"), ("binary",)),
    "margin": (lambda: MarginEarlyStop(k=0.0), ("binary", "three")),
    "margin_val_acc": (lambda: MarginEarlyStop(k=1.0, calib="val", ranking="accuracy"),
                       ("three",)),
    "marginpi": (lambda: MarginPi(pi=0.95), ("binary", "three")),
    "marginwc": (lambda: MarginWorstCase(pi=0.95), ("binary", "three")),
    "marginwc_norm": (lambda: MarginWorstCase(rule="normal"), ("binary",)),
    "own": (lambda: Own(pi=0.95), ("binary", "three")),
    "own_glee": (lambda: Own(pi=0.95, glee=True), ("binary", "three")),
}
REGRESSION = {
    "full_averaging": lambda: FullAveraging(),
    "rf_sklearn_reg": lambda: SklearnRFReg(),
    "ib_reg": lambda: IBRegression(pi=0.95, delta_std=0.1),
    "ib_reg_rand": lambda: IBRegression(pi=0.95, delta_std=0.1, order="random", seed=0),
    "glee_reg": lambda: GleeRegression(pi=0.95, delta_std=0.1, calibrate="normal"),
    "own_reg": lambda: OwnRegression(pi=0.95, delta_std=0.1),
    "own_reg_nu": lambda: OwnRegression(pi=0.95, delta_std=0.1, nu0=4, calibrate="normal"),
}

CASES = ([(name, data) for name, (_, sets) in CLASSIFICATION.items() for data in sets]
         + [(name, "regression") for name in REGRESSION])
CLASSIFICATION_CASES = [c for c in CASES if c[1] != "regression"]
_FITTED: dict[tuple[str, str], object] = {}


def fitted(request, name: str, data: str):
    """Metoda nauczona na zbiorze data; jedna instancja na (metoda, zbiór) w całej sesji."""
    case = request.getfixturevalue(data)
    if (name, data) not in _FITTED:
        make = REGRESSION[name] if data == "regression" else CLASSIFICATION[name][0]
        _FITTED[name, data] = make().fit(case.rf, case.X_train, case.y_train, case.X_val,
                                        case.y_val)
    return _FITTED[name, data], case


def is_random(method) -> bool:
    return getattr(method, "order", None) == "random"


@pytest.mark.parametrize("name,data", CASES)
def test_output_types(request, name, data):
    """Wyjście: etykiety z rf.classes_ (a nie indeksy), n_used całkowite z [1, T]."""
    method, case = fitted(request, name, data)
    y, n_used = method.predict_batch(case.X_test)
    n = len(case.X_test)
    assert np.shape(y) == (n,) and np.shape(n_used) == (n,)
    assert np.issubdtype(np.asarray(n_used).dtype, np.integer)
    assert np.all((1 <= n_used) & (n_used <= T))
    if data == "regression":
        assert np.issubdtype(np.asarray(y).dtype, np.floating)
        assert np.all(np.isfinite(y))
    else:
        # indeks klasy zamiast etykiety: przy "neg"/"pos" inny typ, przy 3, 7, 10 wartości
        # 0, 1, 2 spoza zbioru etykiet
        assert np.asarray(y).dtype == case.rf.classes_.dtype
        assert set(np.unique(y)) <= set(case.rf.classes_)


@pytest.mark.parametrize("name,data", CLASSIFICATION_CASES)
def test_proba_output(request, name, data):
    """Rozkład głosów: (n, l), nieujemny, wiersze sumują się do 1, kolumny w kolejności
    rf.classes_, więc argmax wiersza wskazuje etykietę predykcji."""
    method, case = fitted(request, name, data)
    if is_random(method):
        method.reset_rng()
    y, _ = method.predict_batch(case.X_test)
    if is_random(method):
        method.reset_rng()                  # ten sam przebieg co predict_batch
    proba = method.predict_proba_batch(case.X_test)
    assert proba.shape == (len(case.X_test), len(case.rf.classes_))
    assert np.all(proba >= 0)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-12)
    np.testing.assert_array_equal(case.rf.classes_[proba.argmax(axis=1)], y)


@pytest.mark.parametrize("name,data", CASES)
def test_online_equals_batch(request, name, data):
    """Spójność: predict_one (pętla skalarna) = predict_batch (pętla wektorowa) dla każdej
    próbki. Przy order="random" obie losują inne permutacje, więc test ich nie dotyczy."""
    method, case = fitted(request, name, data)
    if is_random(method):
        pytest.skip("order='random' draws a different permutation per call")
    X = case.X_test[:120]
    y_b, n_b = method.predict_batch(X)
    online = [method.predict_one(x[None, :]) for x in X]
    np.testing.assert_array_equal(n_b, [n for _, n in online])
    if data == "regression":
        np.testing.assert_allclose(y_b, [y for y, _ in online], rtol=1e-12, atol=1e-12)
        return
    np.testing.assert_array_equal(y_b, [y for y, _ in online])
    proba = method.predict_proba_batch(X)
    proba_one = np.stack([method.predict_proba_one(x[None, :]) for x in X])
    np.testing.assert_allclose(proba, proba_one, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name,data", CASES)
def test_input_formats(request, name, data):
    """Lista list, float64, układ Fortrana i DataFrame dają to samo co tablica float32 C."""
    method, case = fitted(request, name, data)
    X = case.X_test[:60]
    reference = None
    for fmt in (np.ascontiguousarray(X, dtype=np.float32), X.tolist(),
                np.asfortranarray(X), pd.DataFrame(X)):
        if is_random(method):
            method.reset_rng()
        y, n_used = method.predict_batch(fmt)
        if reference is None:
            reference = (y, n_used)
        else:
            np.testing.assert_array_equal(y, reference[0])
            np.testing.assert_array_equal(n_used, reference[1])


@pytest.mark.parametrize("name,data", CASES)
def test_bad_shape(request, name, data):
    """FastTree nie sprawdza wejścia: zły kształt musi dać błąd, a nie ciche śmieci."""
    method, case = fitted(request, name, data)
    X = case.X_test[:5]
    for bad in (X[:, :-1], np.c_[X, X[:, :1]], X[0], X[None, :, :]):
        with pytest.raises(ValueError, match="shape"):
            method.predict_batch(bad)
    with pytest.raises(ValueError, match="shape"):
        method.predict_one(X[0])                    # (n_cech,) zamiast (1, n_cech)


@pytest.mark.parametrize("name,data", CASES)
def test_input_not_mutated(request, name, data):
    method, case = fitted(request, name, data)
    X = case.X_test[:40].astype(np.float32)
    copy = X.copy()
    method.predict_batch(X)
    method.predict_one(X[:1])
    np.testing.assert_array_equal(X, copy)


@pytest.mark.parametrize("name,data", CASES)
def test_empty_input(request, name, data):
    """Pusta macierz próbek daje puste wyniki zamiast wyjątku."""
    method, case = fitted(request, name, data)
    if is_random(method):
        # znaleziony błąd: TreeOrder._ask_trees indeksuje tree_ids[0] pustej tablicy
        # (base.py). strict: gdy błąd zostanie naprawiony, test zgłosi XPASS i ten
        # wyjątek trzeba usunąć
        request.applymarker(pytest.mark.xfail(
            raises=IndexError, strict=True,
            reason="known bug: order='random' fails on an empty batch (_ask_trees)"))
    y, n_used = method.predict_batch(np.empty((0, case.X_test.shape[1])))
    assert len(y) == 0 and len(n_used) == 0


@pytest.mark.parametrize("name", list(CLASSIFICATION))
def test_classification_method_rejects_regressor(regression, name):
    with pytest.raises(ValueError, match="forest is RandomForestRegressor"):
        CLASSIFICATION[name][0]().fit(regression.rf, regression.X_train, regression.y_train,
                                      regression.X_val, regression.y_val)


@pytest.mark.parametrize("name", list(REGRESSION))
def test_regression_method_rejects_classifier(binary, name):
    with pytest.raises(ValueError, match="forest is RandomForestClassifier"):
        REGRESSION[name]().fit(binary.rf, binary.X_train, binary.y_train)
