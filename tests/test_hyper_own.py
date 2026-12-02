"""HYPER i OWN (docs/Testy.md).

Odniesienie dla tablicy HYPER: definicja z artykułu (Soto i in., 2016) liczona wprost.
Las to urna T głosów o składzie z rozkładu a priori; odpytane drzewa to losowanie bez
zwracania, więc P(głosy t po s drzewach | skład) jest hipergeometryczne, a P*(t) to
a posteriori P(pełny las ma tego samego, ściśle najsilniejszego lidera). Biblioteka liczy to
samo programowaniem dynamicznym wstecz (hyper_table)."""
import numpy as np
import pytest
from scipy.stats import hypergeom

from quick_inference import Glee, Hyper, IBPruning, Own
from quick_inference.hyper import hyper_table, stop_hyper, urn_composition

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


@pytest.mark.parametrize("pi", [0.9, 0.95])
@pytest.mark.parametrize("kind", ["random", "with_zeros"])
@pytest.mark.parametrize("T_", [8, 9])
def test_hyper_table_brute_force(T_, kind, pi):
    """Parzyste T_ jest potrzebne: tylko wtedy pełny las może mieć remis, a remis to
    niezgodność (przy nieparzystym T_ "przewaga > pozostałe" i ">=" dają to samo)."""
    rng = np.random.default_rng(5)
    prior = rng.random(T_ + 1)
    if kind == "with_zeros":
        prior[3:6] = 0                              # składy niemożliwe -> stany niemożliwe
    prior /= prior.sum()
    np.testing.assert_array_equal(hyper_table(prior, pi), brute_force_table(prior, pi))


class DegenerateHyper(Hyper):
    """A priori: las jednomyślny, z równym prawdopodobieństwem dla każdej z dwóch klas."""

    def _adjust_prior(self, prior):
        degenerate = np.zeros_like(prior)
        degenerate[0] = degenerate[-1] = 0.5
        return degenerate


def test_hyper_degenerate_prior(binary):
    """Gdy las jest na pewno jednomyślny, pierwszy głos ujawnia wynik: P* = 1 po jednym
    drzewie, więc stop po 1 drzewie, a predykcja to głos pierwszego drzewa (sklearn)."""
    method = DegenerateHyper(pi=0.99).fit(binary.rf, binary.X_train)
    assert stop_hyper(np.array([[1, 0], [0, 1]]), method.threshold).all()
    y, n_used = method.predict_batch(binary.X_test)
    assert np.all(n_used == 1)
    np.testing.assert_array_equal(y, hard_vote(binary.rf, binary.X_test, [0]))


def test_urn_composition():
    """Skład urny: suma dokładnie T, każda klasa o mniej niż 1 od T * v / suma(v)."""
    votes = np.random.default_rng(6).integers(0, 30, size=(300, 3))
    votes = votes[votes.sum(axis=1) > 0]
    comp = urn_composition(votes, T)
    assert np.all(comp.sum(axis=1) == T) and np.all(comp >= 0)
    ideal = T * votes / votes.sum(axis=1, keepdims=True)
    assert np.all(np.abs(comp - ideal) < 1)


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


def test_own_lam1_equals_hyper(binary):
    """lam = 1: samo a priori z danych, czyli HYPER (razem z testem lam = 0 wykrywa
    zamianę lam i 1 - lam)."""
    own = Own(pi=0.95, lam=1.0).fit(binary.rf, binary.X_train).predict_batch(binary.X_test)
    hyper = Hyper(pi=0.95).fit(binary.rf, binary.X_train).predict_batch(binary.X_test)
    np.testing.assert_array_equal(own[0], hyper[0])
    np.testing.assert_array_equal(own[1], hyper[1])


@pytest.mark.parametrize("data", ["binary", "three"])
def test_own_glee_is_or(request, data):
    """glee=True: stop, gdy pozwala którakolwiek reguła, więc przy tej samej kolejności
    drzew n_used = min(n_used OWN bez GLEE, n_used GLEE). Parametry dobrane tak, żeby każda
    z reguł była dla części próbek szybsza (przy domyślnym min_votes = 15 GLEE nigdy nie
    wyprzedza OWN i test sprawdzałby tylko OWN)."""
    case = request.getfixturevalue(data)
    fit = dict(rf=case.rf, X_train=case.X_train)
    both = (Own(pi=0.99, glee=True, pi_glee=0.95, min_votes=8).fit(**fit)
            .predict_batch(case.X_test)[1])
    own = Own(pi=0.99).fit(**fit).predict_batch(case.X_test)[1]
    glee = (Glee(pi=0.95, min_votes=8, order="fixed").fit(**fit)
            .predict_batch(case.X_test)[1])
    assert np.any(own < glee) and np.any(glee < own)    # obie reguły coś wnoszą
    np.testing.assert_array_equal(both, np.minimum(own, glee))


PRUNING = {
    "hyper": (lambda: Hyper(pi=0.95), ("binary", "three")),
    "hyper_val": (lambda: Hyper(pi=0.95, calib="val"), ("binary", "three")),
    "hyper_top2": (lambda: Hyper(pi=0.95, multiclass=2), ("three",)),
    "hyper_top2_id": (lambda: Hyper(pi=0.95, multiclass=2, rivals="identified"), ("three",)),
    "own": (lambda: Own(pi=0.95), ("binary", "three")),
    "own_glee": (lambda: Own(pi=0.95, glee=True), ("binary", "three")),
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
