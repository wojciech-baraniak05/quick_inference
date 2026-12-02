"""IB pruning: reguła stopu (docs/Testy.md).

Odniesienie: model urny Pólyi z artykułu (Hernández-Lobato i in., 2009) przy jednostajnym
a priori. Głosy pozostałych r drzew mają wtedy rozkład Dirichleta-wielomianowy
z parametrami (t_i + 1); dla dwóch klas to rozkład beta-dwumianowy. Biblioteka liczy to samo
rekurencją (win_probability) i tablicą z pakietu, test - gotowymi rozkładami scipy."""
from itertools import product

import numpy as np
import pytest
from scipy.stats import betabinom, dirichlet_multinomial

from quick_inference import IBPruning

from conftest import T, prefix_votes, tree_preds


def p_win(votes, T: int) -> float:
    """P(klasa z największą liczbą głosów w votes ma ściśle najwięcej głosów po T drzewach)."""
    t = sorted((int(v) for v in votes), reverse=True)
    r = T - sum(t)
    if r == 0:
        return float(t[0] > max(t[1:]))
    if len(t) == 2:
        x = np.arange(r + 1)                        # głosy lidera wśród pozostałych drzew
        win = t[0] + x > t[1] + (r - x)
        return float(betabinom.pmf(x, r, t[0] + 1, t[1] + 1)[win].sum())
    splits = np.array([s for s in product(range(r + 1), repeat=len(t) - 1) if sum(s) <= r])
    future = np.c_[splits, r - splits.sum(axis=1)]
    final = np.asarray(t) + future
    win = final[:, 0] > final[:, 1:].max(axis=1)
    pmf = dirichlet_multinomial.pmf(future, np.asarray(t) + 1.0, r)
    return float(pmf[win].sum())


@pytest.mark.parametrize("data", ["binary", "three"])
def test_ib_end_to_end(request, data):
    """Kolejność lasu, pi = 0.95. Dla każdej próbki: predykcja = hard voting pierwszych
    n_used drzew (sklearn); w chwili stopu (n_used < T) P(lider wygra) >= 0.95, a jedno
    drzewo wcześniej < 0.95, czyli stop w pierwszym dozwolonym miejscu. Metoda naprawdę
    przerywa wcześnie."""
    case = request.getfixturevalue(data)
    pi = 0.95
    y, n_used = IBPruning(pi=pi).fit(case.rf).predict_batch(case.X_test)
    pred = tree_preds(case.rf, case.X_test)
    l = len(case.rf.classes_)
    votes = prefix_votes(pred, n_used, l)
    np.testing.assert_array_equal(y, case.rf.classes_[votes.argmax(axis=1)])
    before = prefix_votes(pred, n_used - 1, l)
    for i in range(len(y)):
        if n_used[i] < T:
            assert p_win(votes[i], T) >= pi, i
        if n_used[i] > 1:
            assert p_win(before[i], T) < pi, i
    assert n_used.mean() < 0.9 * T
