"""FastTree i metody odniesienia (docs/Testy.md). Odniesienie: publiczne API scikit-learn."""
import numpy as np
import pytest

from quick_inference import FullAveraging, FullVoting, SklearnRF, SklearnRFReg
from quick_inference.trees import fast_trees, to_float32

from conftest import hard_vote


@pytest.mark.parametrize("data", ["binary", "three"])
def test_fast_tree_equals_sklearn(request, data):
    """Każde drzewo: FastTree.predict = indeks klasy z e.predict, predict_proba =
    e.predict_proba (wejście float64, jak podaje je użytkownik)."""
    case = request.getfixturevalue(data)
    X32 = to_float32(case.X_test)
    for tree, e in zip(fast_trees(case.rf), case.rf.estimators_):
        np.testing.assert_array_equal(tree.predict(X32), e.predict(case.X_test).astype(int))
        np.testing.assert_allclose(tree.predict_proba(X32), e.predict_proba(case.X_test),
                                   rtol=0, atol=1e-15)


@pytest.mark.parametrize("data", ["binary", "three"])
def test_full_voting_and_sklearn_rf(request, data):
    case = request.getfixturevalue(data)
    y, n_used = FullVoting().fit(case.rf).predict_batch(case.X_test)
    np.testing.assert_array_equal(y, hard_vote(case.rf, case.X_test))
    assert np.all(n_used == len(case.rf.estimators_))
    rf_method = SklearnRF().fit(case.rf)
    np.testing.assert_array_equal(rf_method.predict_batch(case.X_test)[0],
                                  case.rf.predict(case.X_test))
    np.testing.assert_allclose(rf_method.predict_proba_batch(case.X_test),
                               case.rf.predict_proba(case.X_test), rtol=0, atol=1e-12)


@pytest.mark.parametrize("cls", [FullAveraging, SklearnRFReg])
def test_full_averaging_equals_rf_predict(regression, cls):
    """Średnia wszystkich drzew = rf.predict; sprawdza też FastTree drzew regresyjnych."""
    method = cls().fit(regression.rf)
    y, n_used = method.predict_batch(regression.X_test)
    np.testing.assert_allclose(y, regression.rf.predict(regression.X_test), rtol=1e-12)
    assert np.all(n_used == len(regression.rf.estimators_))
    y1, _ = method.predict_one(regression.X_test[:1])
    assert y1 == pytest.approx(regression.rf.predict(regression.X_test[:1])[0], rel=1e-12)
