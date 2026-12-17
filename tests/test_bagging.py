"""Bagging modeli liniowych i MLP jako zespół metod (FastNet, docs/Testy.md).

Odniesienie: publiczne API scikit-learn - predict każdego członka na jego kolumnach
(estimators_features_) i indeksy bootstrapu z estimators_samples_ (conftest.member_preds,
oob_mask), niezależnie od FastNet i od gałęzi baggingu w calib_data."""
import numpy as np
import pytest
from sklearn.ensemble import BaggingClassifier
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC, LinearSVC

from quick_inference import FastNet, FullVoting, Glee, SklearnRF, SoftmaxStop
from quick_inference.calib_data import oob_votes
from quick_inference.trees import fast_trees, to_float32

from conftest import T, _split, fit_bagging, member_preds, oob_mask, rare_class_data, vote_counts


def _mlp(hidden, activation="relu"):
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden, activation=activation, max_iter=100,
                                       random_state=0))


MEMBERS = {
    "lr": lambda: make_pipeline(StandardScaler(), LogisticRegression()),
    "lr_no_scaler": lambda: LogisticRegression(max_iter=2000),
    "linsvc": lambda: make_pipeline(StandardScaler(), LinearSVC()),
    "mlp_relu": lambda: _mlp((8,)),
    "mlp_tanh_2layers": lambda: _mlp((8, 4), "tanh"),
    "mlp_logistic": lambda: _mlp((6,), "logistic"),
}


def _data(kind: str):
    """(X_train, y_train, X_test, l, seed). "rare": klasa 0 ma w danych uczących kilka próbek,
    więc część bootstrapów jej nie trafia (członek zna klasy 1, 2 i ma jedno wyjście)."""
    if kind == "binary":
        X, y = make_classification(n_samples=500, n_features=8, n_informative=5,
                                   n_redundant=1, flip_y=0.05, random_state=3)
        l, seed = 2, 3
    else:
        (X, y), l, seed = rare_class_data(seed=9), 3, 9
    X_train, _, X_test, y_train, _, _ = _split(X, y, seed)
    return X_train, y_train, X_test, l, seed


@pytest.mark.parametrize("member", MEMBERS)
@pytest.mark.parametrize("kind", ["binary", "rare"])
def test_fast_net_equals_member_predict(member, kind):
    """FastNet.predict = predict członka sklearn na jego kolumnach, dla każdego członka:
    skaler wliczony w wagi, cechy rozwinięte na pełne X, klasy członka bez jednej klasy
    zmapowane na indeksy zespołu, dwie klasy przez znak wyjścia."""
    X_train, y_train, X_test, l, seed = _data(kind)
    bag = fit_bagging(MEMBERS[member](), X_train, y_train, seed)
    # inaczej test nie sprawdza mapowania klas. Wyjątek: członek z sample_weight w fit (sama
    # LogisticRegression) dostaje od baggingu wszystkie próbki z wagami = krotności w
    # bootstrapie, więc zna każdą klasę; Pipeline nie przyjmuje sample_weight i dostaje wiersze
    if kind == "rare" and member != "lr_no_scaler":
        assert any(len(e.classes_) < l for e in bag.estimators_)
    X = np.r_[X_test, X_train]
    expected = member_preds(bag, X)
    got = np.stack([net.predict(to_float32(X)) for net in fast_trees(bag)])
    np.testing.assert_array_equal(got, expected)


def test_fast_net_repeated_features():
    """bootstrap_features=True może dać członkowi tę samą cechę kilka razy: jej wagi się
    sumują."""
    X_train, y_train, X_test, _, seed = _data("binary")
    bag = fit_bagging(MEMBERS["lr"](), X_train, y_train, seed, max_features=1.0,
                      bootstrap_features=True)
    assert any(len(np.unique(f)) < len(f) for f in bag.estimators_features_)
    got = np.stack([net.predict(to_float32(X_test)) for net in fast_trees(bag)])
    np.testing.assert_array_equal(got, member_preds(bag, X_test))


@pytest.mark.parametrize("data", ["bagging_binary", "bagging_three"])
def test_full_voting_on_bagging(request, data):
    """FullVoting = hard voting członków przez ich publiczne predict (remis -> niższy indeks
    klasy), z etykietami bag.classes_ i n_used = T."""
    case = request.getfixturevalue(data)
    bag = case.rf
    y, n_used = FullVoting().fit(bag).predict_batch(case.X_test)
    votes = vote_counts(member_preds(bag, case.X_test), len(bag.classes_))
    np.testing.assert_array_equal(y, bag.classes_[votes.argmax(axis=1)])
    np.testing.assert_array_equal(n_used, T)


@pytest.mark.parametrize("data", ["bagging_binary", "bagging_three"])
def test_oob_votes_on_bagging(request, data):
    """Głosy out-of-bag = głosy członków, które nie widziały próbki (estimators_samples_)."""
    case = request.getfixturevalue(data)
    bag = case.rf
    pred = np.where(oob_mask(bag, len(case.X_train)), member_preds(bag, case.X_train), -1)
    np.testing.assert_array_equal(oob_votes(bag, case.X_train),
                                  vote_counts(pred, len(bag.classes_)))


@pytest.mark.parametrize("make", [lambda: SoftmaxStop(pi=0.95, voting="soft"),
                                  lambda: Glee(pi=0.95, voting="soft"),
                                  lambda: SklearnRF()],
                         ids=["softmax_soft", "glee_soft", "rf_sklearn"])
def test_soft_voting_refuses_bagging(bagging_binary, make):
    """Soft voting czyta rozkłady klas liści drzew: na baggingu ValueError już w fit."""
    case = bagging_binary
    with pytest.raises(ValueError, match="random forest"):
        make().fit(case.rf, case.X_train, case.y_train, case.X_val, case.y_val)


@pytest.mark.parametrize("member", [SVC(), make_pipeline(MinMaxScaler(), LogisticRegression())],
                         ids=["kernel_svc", "other_scaler"])
def test_fast_net_refuses_unsupported_member(member):
    """Członek bez wag liniowych / warstw MLP albo Pipeline z innym krokiem: ValueError."""
    X_train, y_train, _, _, seed = _data("binary")
    bag = BaggingClassifier(member, n_estimators=3, random_state=seed).fit(X_train, y_train)
    with pytest.raises(ValueError, match="FastNet"):
        FastNet(bag.estimators_[0], bag.estimators_features_[0], bag.n_features_in_)
