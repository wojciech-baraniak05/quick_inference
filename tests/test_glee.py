"""GLEE (docs/Testy.md). Odniesienie: reguła z artykułu COMET (Basilico i in., 2011,
rozdz. II-C) zapisana wprost w teście, test dwumianowy scipy (przedział dokładny), sklearn
(głosy drzew) i przypadki policzone ręcznie."""
import numpy as np
import pytest
from scipy.stats import binomtest, norm

from quick_inference import Glee
from quick_inference.glee import alpha_from_pi, default_min_votes, glee_table

from conftest import T, hard_vote, prefix_votes, tree_preds, tree_probas, vote_counts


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


def test_min_votes_from_paper():
    """Artykuł, rozdz. II-C: 15, 30 i 45 głosów dla alpha = 1e-2, 1e-3, 1e-4."""
    assert [default_min_votes(a) for a in (1e-2, 1e-3, 1e-4)] == [15, 30, 45]
    assert default_min_votes(0.05) == 15
    assert alpha_from_pi(0.99) == 0.01                  # bez 0.010000000000000009


@pytest.mark.parametrize("alpha", [0.01, 0.05])
def test_exact_interval(alpha):
    """interval="exact": stop, gdy jednostronny test dwumianowy (H0: p = 1/2) odrzuca
    przy poziomie alpha, czyli dolna granica Cloppera-Pearsona > 1/2."""
    expected = []
    for t2 in range(T // 2 + 1):
        ok = [t1 for t1 in range(1, T - t2 + 1)
              if binomtest(t1, t1 + t2, 0.5, alternative="greater").pvalue < alpha]
        expected.append(ok[0] if ok else T + 1)
    np.testing.assert_array_equal(glee_table(T, alpha, interval="exact"), expected)


@pytest.mark.parametrize("fpc", [False, True])
@pytest.mark.parametrize("one_sided", [True, False])
@pytest.mark.parametrize("T_", [50, T])
def test_wald_interval(T_, fpc, one_sided):
    """Parzyste T_: remis po wszystkich drzewach (p = 1/2, szerokość 0) nie jest stopem."""
    alpha = 0.05
    expected = []
    for t2 in range(T_ // 2 + 1):
        ok = [t1 for t1 in range(T_ - t2 + 1) if wald_stop(t1, t2, T_, alpha, fpc, one_sided)]
        expected.append(ok[0] if ok else T_ + 1)
    np.testing.assert_array_equal(glee_table(T_, alpha, 1, fpc, one_sided), expected)


def test_fpc_hand():
    """T = 51, głosy 26 : 25 po wszystkich drzewach. Z poprawką: n = T, więc szerokość 0
    i stop przy 26 > 25.5. Bez poprawki: 26/51 - 1.645 sqrt(0.25 / 51) = 0.51 - 0.115
    < 0.5, więc nigdy (T + 1). T = 50, głosy 25 : 25 po wszystkich drzewach: p = 1/2
    i szerokość 0, ale remis nie jest wygraną (warunek ostry), więc nigdy (51)."""
    assert glee_table(T, 0.05, 1, fpc=True)[25] == 26
    assert glee_table(T, 0.05, 1, fpc=False)[25] == T + 1
    assert glee_table(50, 0.05, 1, fpc=True)[25] == 51


def test_exact_min_trees(binary):
    """Jednomyślne głosy: p-wartość 0.5^n; 0.5^6 = 0.0156 < 0.02 <= 0.5^5 = 0.031, więc przy
    pi = 0.98 najmniej 6 drzew."""
    assert glee_table(T, alpha_from_pi(0.98), interval="exact")[0] == 6
    _, n_used = (Glee(pi=0.98, interval="exact", order="fixed").fit(binary.rf)
                 .predict_batch(binary.X_test))
    assert n_used.min() == 6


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


@pytest.mark.parametrize("data", ["binary", "three"])
def test_soft_voting(request, data):
    """voting="soft": rozkład = średnia predict_proba pierwszych n_used drzew (sklearn),
    predykcja = jej argmax."""
    case = request.getfixturevalue(data)
    method = Glee(pi=0.95, voting="soft", order="fixed").fit(case.rf)
    y, n_used = method.predict_batch(case.X_test)
    probas = tree_probas(case.rf, case.X_test)               # (T, n, l)
    asked = np.arange(T)[:, None] < n_used[None, :]
    mean = (probas * asked[:, :, None]).sum(axis=0) / n_used[:, None]
    np.testing.assert_allclose(method.predict_proba_batch(case.X_test), mean, atol=1e-12)
    np.testing.assert_array_equal(y, case.rf.classes_[mean.argmax(axis=1)])
    assert n_used.mean() < 0.9 * T


def test_random_order(binary):
    """order="random": każde drzewo pytane najwyżej raz (głosy <= głosy pełnego lasu dla
    każdej klasy), po wszystkich drzewach wynik pełnego lasu; seed daje powtarzalność,
    a reset_rng powtarza pierwsze losowania po fit."""
    X = binary.X_test
    method = Glee(pi=0.95, seed=0).fit(binary.rf)
    y, n_used, votes = method.predict_votes_batch(X)
    full = vote_counts(tree_preds(binary.rf, X), 2)
    assert np.all(votes <= full) and np.all(votes.sum(axis=1) == n_used)
    done = n_used == T
    np.testing.assert_array_equal(y[done], hard_vote(binary.rf, X[done]))

    same = Glee(pi=0.95, seed=0).fit(binary.rf).predict_batch(X)
    np.testing.assert_array_equal(same[1], n_used)
    other = Glee(pi=0.95, seed=1).fit(binary.rf).predict_batch(X)
    assert np.any(other[1] != n_used)                   # seed naprawdę zmienia kolejność

    second = method.predict_batch(X)[1]                 # bez reset_rng: nowe permutacje
    assert np.any(second != n_used)
    method.reset_rng()
    np.testing.assert_array_equal(method.predict_batch(X)[1], n_used)
