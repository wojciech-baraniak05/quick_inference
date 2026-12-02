"""MARGIN i liczba drzew potrzebna przy najgorszym przypadku (docs/Testy.md).

Odniesienie: głosy out-of-bag liczone przez publiczne rf.estimators_samples_ i predict
drzew sklearn (biblioteka: prywatne rf._get_estimators_indices i FastTree), wzór N* z
artykułu (Barbareschi, Emmanuele, 2025) i przegląd wszystkich podzbiorów drzew dla
małego T."""
from itertools import combinations

import numpy as np
import pytest

from quick_inference import MarginEarlyStop
from quick_inference.margin import trees_needed

from conftest import T, oob_mask, tree_preds, vote_counts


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
