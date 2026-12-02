"""FastTree, metody odniesienia i wyniki wspólne dla metod jednego lasu (docs/Testy.md).
Odniesienie: publiczne API scikit-learn."""
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from quick_inference import FullAveraging, FullVoting, Hyper, MarginPi, SklearnRF, SklearnRFReg
from quick_inference.base import fast_reg_trees, fast_trees, to_float32
from quick_inference.oob import oob_predictions, sample_rows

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


def test_fast_reg_tree_equals_sklearn(regression):
    X32 = to_float32(regression.X_test)
    for tree, e in zip(fast_reg_trees(regression.rf), regression.rf.estimators_):
        np.testing.assert_array_equal(tree.predict(X32), e.predict(regression.X_test))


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
    method = cls().fit(regression.rf)
    y, n_used = method.predict_batch(regression.X_test)
    np.testing.assert_allclose(y, regression.rf.predict(regression.X_test), rtol=1e-12)
    assert np.all(n_used == len(regression.rf.estimators_))
    y1, _ = method.predict_one(regression.X_test[:1])
    assert y1 == pytest.approx(regression.rf.predict(regression.X_test[:1])[0], rel=1e-12)


def test_shared_results_readonly(binary):
    """Wyniki liczone raz na las (forest_memo) są wspólne: zapis jednej metody nie może
    zmienić kalibracji innej."""
    hyper = Hyper(pi=0.95).fit(binary.rf, binary.X_train)
    with pytest.raises(ValueError, match="read-only"):
        hyper.threshold[0, 0] = 1
    rows = sample_rows(binary.rf, binary.X_train)
    oob, pred = oob_predictions(binary.rf, binary.X_train, rows)[0]
    with pytest.raises(ValueError, match="read-only"):
        pred[0] = 1
    margin = MarginPi().fit(binary.rf, binary.X_train, binary.y_train)
    with pytest.raises(ValueError, match="read-only"):
        margin.ranking_order[0] = 0


def test_cache_invalidated_on_refit(binary):
    """Ten sam obiekt lasu nauczony ponownie: drzewa i kalibracja muszą pochodzić z nowego
    lasu (jak dla świeżego lasu o tym samym seedzie), a nie z pamięci podręcznej."""
    X, y = binary.X_train, binary.y_train

    def forest(seed):
        return RandomForestClassifier(n_estimators=51, max_depth=3, random_state=seed).fit(X, y)

    rf = forest(10)
    first = Hyper(pi=0.95).fit(rf, X).prior.copy()
    FullVoting().fit(rf).predict_batch(binary.X_test)
    rf.set_params(random_state=11).fit(X, y)
    fresh = forest(11)
    again = Hyper(pi=0.95).fit(rf, X).prior
    np.testing.assert_array_equal(again, Hyper(pi=0.95).fit(fresh, X).prior)
    assert not np.array_equal(again, first)
    y_pred, _ = FullVoting().fit(rf).predict_batch(binary.X_test)
    np.testing.assert_array_equal(y_pred, hard_vote(fresh, binary.X_test))
