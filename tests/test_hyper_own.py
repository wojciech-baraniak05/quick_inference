"""HYPER i OWN (docs/Testy.md).

Odniesienie dla tablicy HYPER: definicja z artykułu (Soto i in., 2016) liczona wprost.
Las to urna T głosów o składzie z rozkładu a priori; odpytane drzewa to losowanie bez
zwracania, więc P(głosy t po s drzewach | skład) jest hipergeometryczne, a P*(t) to
a posteriori P(pełny las ma tego samego, ściśle najsilniejszego lidera). Biblioteka liczy to
samo programowaniem dynamicznym wstecz (hyper_table)."""
import numpy as np
import pytest
from scipy.stats import hypergeom

from quick_inference import Hyper, IBPruning, Own
from quick_inference.hyper import hyper_table

from conftest import T, binomial_slack, hard_vote, prefix_votes, tree_preds


def brute_force_table(prior: np.ndarray, pi: float) -> np.ndarray:
    """Dwie klasy: threshold[c, r] = 1 + największa liczba głosów lidera c przy r głosach
    rywala, przy której nie wolno przerwać (0, gdy wolno zawsze). Wolno, gdy wynik jest już
    przesądzony (przewaga > liczba pozostałych drzew) albo stan jest możliwy przy tym
    a priori i P* >= pi."""
    T_ = len(prior) - 1
    comp0 = np.arange(T_ + 1)                       # głosy klasy 0 w pełnym lesie
    threshold = np.zeros((2, T_ + 1), dtype=int)
    for s in range(1, T_):
        for t0 in range(s + 1):
            t = (t0, s - t0)
            c = 0 if t0 >= t[1] else 1              # remis -> niższy indeks
            top, rest = t[c], t[1 - c]
            lik = prior * hypergeom.pmf(t0, T_, comp0, s)
            final_c = comp0 if c == 0 else T_ - comp0
            wins = final_c > T_ - final_c
            h, g = lik.sum(), lik[wins].sum()
            if not (top - rest > T_ - s or (h > 0 and g >= pi * h)):
                threshold[c, rest] = max(threshold[c, rest], top + 1)
    return threshold


def test_hyper_table_brute_force():
    """Parzyste T_ = 8 jest potrzebne: tylko wtedy pełny las może mieć remis, a remis to
    niezgodność (przy nieparzystym T_ "przewaga > pozostałe" i ">=" dają to samo). Zera
    w a priori dają składy, a więc i stany, niemożliwe."""
    T_ = 8
    rng = np.random.default_rng(5)
    prior = rng.random(T_ + 1)
    prior[3:6] = 0
    prior /= prior.sum()
    np.testing.assert_array_equal(hyper_table(prior, 0.95), brute_force_table(prior, 0.95))


@pytest.mark.parametrize("data", ["binary", "three"])
def test_own_lam0_equals_ib(request, data):
    """lam = 0: jednostajne a priori składów, przy którym HYPER sprowadza się do IB
    (jednostajny rozkład składów = urna Pólyi). Dwa różne algorytmy (programowanie
    dynamiczne vs rekurencja i tablica z pakietu) muszą dać te same decyzje."""
    case = request.getfixturevalue(data)
    own = Own(pi=0.95, lam=0.0).fit(case.rf, case.X_train).predict_batch(case.X_test)
    ib = IBPruning(pi=0.95).fit(case.rf).predict_batch(case.X_test)
    np.testing.assert_array_equal(own[0], ib[0])
    np.testing.assert_array_equal(own[1], ib[1])


PRUNING = {
    "hyper": (lambda: Hyper(pi=0.95), ("binary", "three")),
    "own": (lambda: Own(pi=0.95), ("three",)),
}


@pytest.mark.parametrize("name,data", [(n, d) for n, (_, sets) in PRUNING.items()
                                       for d in sets])
def test_prefix_and_guarantee(request, name, data):
    """Kolejność lasu: predykcja i rozkład = głosy pierwszych n_used drzew (sklearn);
    zgodność z pełnym lasem >= pi - 3 sigma (gwarancja metody); metoda przerywa wcześnie."""
    case = request.getfixturevalue(data)
    pi = 0.95
    method = PRUNING[name][0]().fit(case.rf, case.X_train, case.y_train, case.X_val,
                                    case.y_val)
    y, n_used = method.predict_batch(case.X_test)
    l = len(case.rf.classes_)
    votes = prefix_votes(tree_preds(case.rf, case.X_test), n_used, l)
    np.testing.assert_array_equal(y, case.rf.classes_[votes.argmax(axis=1)])
    np.testing.assert_allclose(method.predict_proba_batch(case.X_test),
                               votes / n_used[:, None], rtol=0, atol=1e-15)
    agreement = np.mean(y == hard_vote(case.rf, case.X_test))
    assert agreement >= pi - binomial_slack(pi, len(y))
    assert n_used.mean() < 0.9 * T
