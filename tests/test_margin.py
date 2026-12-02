"""MARGIN, MarginPi, MarginWorstCase (docs/Testy.md).

Odniesienie: głosy out-of-bag liczone przez publiczne rf.estimators_samples_ i predict
drzew sklearn (biblioteka: prywatne rf._get_estimators_indices i FastTree), wzór N* z
artykułu (Barbareschi, Emmanuele, 2025) i przegląd wszystkich podzbiorów drzew dla
małego T."""
from itertools import combinations

import numpy as np
import pytest

from quick_inference import MarginEarlyStop, MarginPi, MarginWorstCase
from quick_inference.margin import n_trees_for_quantile, trees_needed

from conftest import T, hard_vote, oob_mask, tree_preds, vote_counts


def oob_calibration(case):
    """(pred (T, n) z -1 dla drzew, które widziały próbkę, y indeksy klas) dla próbek
    uczących z co najmniej dwoma głosami out-of-bag (margines bez jednego drzewa musi być
    określony)."""
    pred = np.where(oob_mask(case.rf, len(case.X_train)), tree_preds(case.rf, case.X_train), -1)
    keep = (pred >= 0).sum(axis=0) >= 2
    return pred[:, keep], np.searchsorted(case.rf.classes_, case.y_train[keep])


def margins(votes, y):
    """(głosy klasy prawdziwej - najlepsza inna) / liczba głosów."""
    rows = np.arange(len(y))
    others = votes.astype(float)
    others[rows, y] = -np.inf
    return (votes[rows, y] - others.max(axis=1)) / votes.sum(axis=1)


def margin_mu_sigma(case):
    """mu, sigma marginesu próbek poprawnie sklasyfikowanych głosowaniem out-of-bag."""
    pred, y = oob_calibration(case)
    votes = vote_counts(pred, len(case.rf.classes_))
    correct = votes.argmax(axis=1) == y
    mg = margins(votes[correct], y[correct])
    return mg.mean(), mg.std()


@pytest.mark.parametrize("data", ["binary", "three"])
def test_margin_n_star(request, data):
    """N* = T (mu + k sigma), w górę, w [1, T]."""
    case = request.getfixturevalue(data)
    mu, sigma = margin_mu_sigma(case)
    for k in (0.0, 1.0, 50.0):
        method = MarginEarlyStop(k=k).fit(case.rf, case.X_train, case.y_train)
        assert method.n_star == int(np.clip(np.ceil(T * (mu + k * sigma)), 1, T)), k
    assert method.n_star == T                           # duże k: wszystkie drzewa


@pytest.mark.parametrize("data", ["binary", "three"])
def test_margin_norank_prediction(request, data):
    """ranking="none": głosuje N* pierwszych drzew lasu, tyle samo dla każdej próbki."""
    case = request.getfixturevalue(data)
    method = MarginEarlyStop(k=0.5, ranking="none").fit(case.rf, case.X_train, case.y_train)
    y, n_used = method.predict_batch(case.X_test)
    assert 1 < method.n_star < T and np.all(n_used == method.n_star)
    np.testing.assert_array_equal(y, hard_vote(case.rf, case.X_test, range(method.n_star)))


def test_ranking_accuracy(three):
    """ranking="accuracy": drzewa od najwyższej trafności out-of-bag (remis: kolejność
    lasu); głosuje N* pierwszych drzew tej kolejności."""
    pred, y = oob_calibration(three)
    voting = pred >= 0
    accuracy = ((pred == y) & voting).sum(axis=1) / voting.sum(axis=1)
    order = np.argsort(-accuracy, kind="stable")
    method = MarginEarlyStop(k=0.5, ranking="accuracy").fit(three.rf, three.X_train,
                                                            three.y_train)
    np.testing.assert_array_equal(method.ranking_order, order)
    y_pred, _ = method.predict_batch(three.X_test)
    np.testing.assert_array_equal(y_pred, hard_vote(three.rf, three.X_test,
                                                    order[:method.n_star]))


def test_ranking_mean_d_m(binary):
    """ranking="mean_d_m" (artykuł): średni spadek marginesu próbki po usunięciu głosu
    drzewa, po próbkach, na które drzewo głosuje; liczone wprost dla każdego drzewa."""
    pred, y = oob_calibration(binary)
    votes = vote_counts(pred, 2)
    full = margins(votes, y)
    score = np.empty(T)
    for i in range(T):
        on = np.flatnonzero(pred[i] >= 0)
        without = votes[on].copy()
        without[np.arange(len(on)), pred[i, on]] -= 1
        score[i] = (full[on] - margins(without, y[on])).mean()
    order = MarginEarlyStop().fit(binary.rf, binary.X_train, binary.y_train).ranking_order
    assert sorted(order) == list(range(T))
    assert np.all(np.diff(score[order]) <= 1e-12)     # nierosnąco wg spadku marginesu


@pytest.mark.parametrize("data", ["binary", "three"])
def test_marginpi_val(request, data):
    """calib="val", ranking="none": N* = najmniejsze n, od którego (dla każdego n' >= n)
    głosowanie n' pierwszych drzew zgadza się z pełnym lasem na >= pi zbioru walidacyjnego."""
    case = request.getfixturevalue(data)
    pi = 0.95
    pred = tree_preds(case.rf, case.X_val)
    l = len(case.rf.classes_)
    full = vote_counts(pred, l).argmax(axis=1)
    agree = np.array([np.mean(vote_counts(pred[:n], l).argmax(axis=1) == full)
                      for n in range(1, T + 1)])
    expected = next(n for n in range(1, T + 1) if np.all(agree[n - 1:] >= pi))
    method = MarginPi(pi=pi, ranking="none", calib="val").fit(
        case.rf, case.X_train, case.y_train, case.X_val, case.y_val)
    assert method.n_star == expected
    assert 1 < expected < T                             # przypadek nietrywialny
    y, _ = method.predict_batch(case.X_test)
    np.testing.assert_array_equal(y, hard_vote(case.rf, case.X_test, range(expected)))


def brute_force_needed(votes) -> int:
    """Najmniejsze n, przy którym każdy podzbiór n z T drzew ma tego samego, ściśle
    najsilniejszego lidera co cały las (T przy remisie w całym lesie)."""
    trees = np.repeat(np.arange(len(votes)), votes)     # klasa każdego drzewa
    T_ = len(trees)
    full = np.bincount(trees, minlength=len(votes))
    if np.sort(full)[-1] == np.sort(full)[-2]:
        return T_
    leader = full.argmax()
    for n in range(1, T_ + 1):
        ok = True
        for subset in combinations(trees, n):
            c = np.bincount(subset, minlength=len(votes))
            if not (c[leader] > np.delete(c, leader).max()):
                ok = False
                break
        if ok:
            return n
    raise AssertionError("unreachable")


def test_trees_needed_brute_force():
    rng = np.random.default_rng(7)
    T_ = 7
    cases = [rng.multinomial(T_, rng.dirichlet(np.ones(3))) for _ in range(30)]
    cases += [np.array([7, 0, 0]), np.array([4, 3, 0]), np.array([3, 3, 1])]
    votes = np.array(cases)
    np.testing.assert_array_equal(trees_needed(votes, T_),
                                  [brute_force_needed(v) for v in votes])


def test_quantile_hand():
    """Kwantyl "w górę": 98 z 100 próbek ma need <= 98 (0.98 * 100 = 98.00000000000001
    w arytmetyce zmiennoprzecinkowej nie może dać 99)."""
    need = np.arange(1, 101)
    assert n_trees_for_quantile(need, 0.98) == 98
    assert n_trees_for_quantile(need, 1.0) == 100
    assert n_trees_for_quantile(need, 0.001) == 1


def test_worst_case_quantile_val(binary):
    """Zbiór walidacyjny: głosuje cały las (m = T), więc próbka o przewadze L potrzebuje
    T - L + 1 drzew (usunięcie L - 1 drzew lidera zostawia ścisłą przewagę); N* to kwantyl
    rzędu pi tych liczb."""
    pi = 0.9
    votes = vote_counts(tree_preds(binary.rf, binary.X_val), 2)
    lead = np.abs(votes[:, 0] - votes[:, 1])
    need = np.sort(np.clip(T - lead + 1, 1, T))
    expected = need[int(np.ceil(pi * len(need))) - 1]
    method = MarginWorstCase(pi=pi, ranking="none", calib="val").fit(
        binary.rf, binary.X_train, binary.y_train, binary.X_val, binary.y_val)
    assert method.n_star == expected


def test_worst_case_normal(three):
    """rule="normal": N* = T (1 - mu + k sigma), w górę, w [1, T]."""
    mu, sigma = margin_mu_sigma(three)
    method = MarginWorstCase(rule="normal", k=0.5).fit(three.rf, three.X_train, three.y_train)
    assert method.n_star == int(np.clip(np.ceil(T * (1 - mu + 0.5 * sigma)), 1, T))


def test_set_k_and_pi_without_refit(binary):
    """set_k / set_pi zmieniają N* tak samo jak nowa metoda z tym parametrem."""
    fit = (binary.rf, binary.X_train, binary.y_train)
    margin = MarginEarlyStop(k=0.0).fit(*fit).set_k(1.0)
    assert margin.n_star == MarginEarlyStop(k=1.0).fit(*fit).n_star
    marginpi = MarginPi(pi=0.9).fit(*fit).set_pi(0.99)
    assert marginpi.n_star == MarginPi(pi=0.99).fit(*fit).n_star
    with pytest.raises(ValueError, match="needs rule='normal'"):
        MarginWorstCase().fit(*fit).set_k(1.0)
