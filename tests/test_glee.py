"""GLEE (docs/Testy.md). Odniesienie: reguła z artykułu COMET (Basilico i in., 2011,
rozdz. II-C) zapisana wprost w teście i sklearn (głosy drzew)."""
import numpy as np
import pytest
from scipy.stats import norm

from quick_inference import Glee

from conftest import T, prefix_votes, tree_preds


def wald_stop(t1: int, t2: int, T_: int, alpha: float, fpc: bool = True,
              one_sided: bool = True) -> bool:
    """Reguła z artykułu dla lidera (t1) i drugiej klasy (t2): dolna granica przedziału
    Walda dla odsetka lidera p = t1 / n, n = t1 + t2, z poprawką na populację skończoną
    sqrt((T - n) / (T - 1)) dla n > 5% T, przekracza 1/2."""
    n = t1 + t2
    if n == 0:
        return False
    p = t1 / n
    z = norm.ppf(1 - (alpha if one_sided else alpha / 2))
    half = z * np.sqrt(p * (1 - p) / n)
    if fpc and n > 0.05 * T_:
        half *= np.sqrt((T_ - n) / (T_ - 1))
    return p - half > 0.5


@pytest.mark.parametrize("data", ["binary", "three"])
def test_glee_end_to_end(request, data):
    """Kolejność lasu, pi = 0.95 (alpha = 0.05, min 15 drzew): predykcja = hard voting
    pierwszych n_used drzew; n_used >= 15; reguła Walda dla lidera i drugiej klasy spełniona
    w chwili stopu i niespełniona drzewo wcześniej (gdy wolno już było przerwać)."""
    case = request.getfixturevalue(data)
    y, n_used = Glee(pi=0.95, order="fixed").fit(case.rf).predict_batch(case.X_test)
    pred = tree_preds(case.rf, case.X_test)
    l = len(case.rf.classes_)
    votes = prefix_votes(pred, n_used, l)
    np.testing.assert_array_equal(y, case.rf.classes_[votes.argmax(axis=1)])
    assert n_used.min() >= 15
    before = prefix_votes(pred, n_used - 1, l)
    for i in range(len(y)):
        t = np.sort(votes[i])[::-1]
        if n_used[i] < T:
            assert wald_stop(t[0], t[1], T, 0.05), i
        if n_used[i] - 1 >= 15:
            t = np.sort(before[i])[::-1]
            assert not wald_stop(t[0], t[1], T, 0.05), i
    assert n_used.mean() < 0.9 * T
