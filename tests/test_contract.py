"""Kontrakt wejścia i wyjścia wspólny dla metod (docs/Testy.md).

Każda metoda jest tu opisana jedną fabryką; dodanie fabryki nowej metody uruchamia dla niej
oba sprawdzenia poniżej. Fabryki obejmują po jednym przedstawicielu każdej ścieżki kodu:
SequentialPruning (IB), FixedVoting (MarginPi) i pętlę regresyjną (GLEEREG), także na baggingu
regresji logistycznej i MLP (bagging_binary, bagging_three: członkowie FastNet). Poprawność
wartości sprawdzają testy z odniesieniem w plikach poszczególnych metod.
test_online_equals_batch jest testem spójności (dwie ścieżki kodu biblioteki), a nie
odniesieniem."""
import numpy as np
import pytest

from quick_inference import GleeRegression, IBPruning, MarginPi, SoftmaxStop

from conftest import T

# nazwa -> (konstruktor, zbiory, na których jest sprawdzana)
CLASSIFICATION = {
    "ib": (lambda: IBPruning(pi=0.95), ("three", "bagging_binary", "bagging_three")),
    "marginpi": (lambda: MarginPi(pi=0.95), ("three", "bagging_binary", "bagging_three")),
    "softmax": (lambda: SoftmaxStop(pi=0.95),
                ("binary", "three", "bagging_binary", "bagging_three")),
    "softmax_soft": (lambda: SoftmaxStop(pi=0.95, voting="soft"), ("binary", "three")),
}
REGRESSION = {
    "glee_reg": lambda: GleeRegression(pi=0.95, delta_std=0.1),
}

CASES = ([(name, data) for name, (_, sets) in CLASSIFICATION.items() for data in sets]
         + [(name, "regression") for name in REGRESSION])
_FITTED: dict[tuple[str, str], object] = {}


def fitted(request, name: str, data: str):
    """Metoda nauczona na zbiorze data; jedna instancja na (metoda, zbiór) w całej sesji."""
    case = request.getfixturevalue(data)
    if (name, data) not in _FITTED:
        make = REGRESSION[name] if data == "regression" else CLASSIFICATION[name][0]
        _FITTED[name, data] = make().fit(case.rf, case.X_train, case.y_train, case.X_val,
                                        case.y_val)
    return _FITTED[name, data], case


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
        # indeks klasy zamiast etykiety: przy 3, 7, 10 wartości 0, 1, 2 spoza zbioru etykiet
        assert np.asarray(y).dtype == case.rf.classes_.dtype
        assert set(np.unique(y)) <= set(case.rf.classes_)


@pytest.mark.parametrize("name,data", CASES)
def test_online_equals_batch(request, name, data):
    """Spójność: predict_one (pętla skalarna) = predict_batch (pętla wektorowa) dla każdej
    próbki, a dla klasyfikacji także predict_proba_one = predict_proba_batch."""
    method, case = fitted(request, name, data)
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
