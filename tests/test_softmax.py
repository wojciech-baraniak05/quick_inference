"""SOFTMAX: reguła stopu i kalibracja temperatury (docs/Testy.md).

Odniesienie: przewaga policzona ręcznie z logit(pi) (dwie klasy), scipy.special.softmax
(wiele klas), pierwiastek równania znaleziony przez scipy.optimize.brentq, definicja granicy
Cloppera-Pearsona przez rozkład dwumianowy scipy, metoda największych reszt policzona wprost
i naiwna symulacja stopu próbka po próbce dla siatki beta. Predykcje drzew przez publiczne
API scikit-learn (conftest), a nie FastTree."""
import math

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import softmax
from scipy.stats import binom

from quick_inference import SoftmaxStop
from quick_inference.softmax import (CP_LEVEL, allowed, calibrate_beta, min_beta, top_gaps,
                                     urn_trajectories)

from conftest import T, hard_vote, prefix_votes, tree_preds, vote_counts


def leader_prob(votes, beta) -> float:
    """Prawdopodobieństwo lidera (argmax, remis -> niższy indeks) w softmax(beta * głosy)."""
    votes = np.asarray(votes, dtype=float)
    return float(softmax(beta * votes)[votes.argmax()])


@pytest.mark.parametrize("beta,lead", [(1.0, 3), (0.5, 6)])
def test_fixed_beta_binary_lead(binary, beta, lead):
    """Dwie klasy, pi = 0.95: softmax lidera >= pi <=> przewaga >= logit(pi) / beta, a
    logit(0.95) = ln 19 = 2.944, więc stop przy przewadze 3 (beta = 1) albo 6 (beta = 0.5),
    w pierwszym takim miejscu; predykcja = hard voting pierwszych n_used drzew."""
    y, n_used = SoftmaxStop(pi=0.95, beta=beta).fit(binary.rf).predict_batch(binary.X_test)
    pred = tree_preds(binary.rf, binary.X_test)
    votes = prefix_votes(pred, n_used, 2)
    np.testing.assert_array_equal(y, binary.rf.classes_[votes.argmax(axis=1)])
    gap = np.abs(votes[:, 0] - votes[:, 1])
    before = prefix_votes(pred, n_used - 1, 2)
    gap_before = np.abs(before[:, 0] - before[:, 1])
    stopped = n_used < T
    assert stopped.any()
    assert np.all(gap[stopped] >= lead)
    assert np.all(gap_before[n_used > 1] < lead)


def test_fixed_beta_multiclass_rule(three):
    """Trzy klasy: w chwili stopu softmax(beta * głosy) daje liderowi >= pi (scipy), drzewo
    wcześniej < pi."""
    pi, beta = 0.9, 0.8
    y, n_used = SoftmaxStop(pi=pi, beta=beta).fit(three.rf).predict_batch(three.X_test)
    pred = tree_preds(three.rf, three.X_test)
    votes = prefix_votes(pred, n_used, 3)
    np.testing.assert_array_equal(y, three.rf.classes_[votes.argmax(axis=1)])
    before = prefix_votes(pred, n_used - 1, 3)
    assert (n_used < T).any()
    for i in range(len(y)):
        if n_used[i] < T:
            assert leader_prob(votes[i], beta) >= pi, i
        if n_used[i] > 1:
            assert leader_prob(before[i], beta) < pi, i


def root_beta(votes, pi) -> float:
    """Pierwiastek sum_j exp(-beta d_j) = (1 - pi) / pi dla przewag d_j lidera nad rywalami
    (brentq); inf przy remisie lidera."""
    top = np.sort(np.asarray(votes))[::-1]
    d = top[0] - top[1:]
    if d.min() == 0:
        return np.inf
    eps = (1 - pi) / pi
    return brentq(lambda x: np.exp(-x * d).sum() - eps, 1e-9, 100.0, xtol=1e-14)


def test_min_beta_root():
    """min_beta = pierwiastek z brentq dla losowych stanów 4 klas i stanów z równymi
    rywalami; dla dwóch klas logit(pi) / d; remis lidera -> inf."""
    pi = 0.97
    votes = np.r_[np.random.default_rng(3).integers(0, 30, size=(200, 4)),
                  [[5, 2, 2, 2], [7, 3, 3, 0], [9, 9, 1, 0]]]
    got = min_beta(top_gaps(votes), pi)
    for v, b in zip(votes, got):
        want = root_beta(v, pi)
        assert b == want if want == np.inf else b == pytest.approx(want, rel=1e-9)
    assert min_beta(np.array([[4]]), pi)[0] == pytest.approx(math.log(pi / (1 - pi)) / 4)


def test_top_gaps_by_hand():
    np.testing.assert_array_equal(top_gaps(np.array([[1, 5, 3], [2, 2, 0]])),
                                  [[2, 4], [0, 2]])


def naive_outcomes(ordered, l, pi, beta):
    """Dla każdej próbki (kolumny ordered, -1: brak głosu): czy decyzja przy stopie (pierwszy
    prefiks z softmax lidera >= pi, scipy) = głosowanie wszystkich jej drzew; bez stopu -
    zgodna."""
    n = ordered.shape[1]
    rows = np.arange(n)
    full = vote_counts(ordered, l).argmax(axis=1)
    votes = np.zeros((n, l))
    outcome = np.ones(n, dtype=bool)
    active = np.ones(n, dtype=bool)
    for step in ordered:
        voted = step >= 0
        votes[rows[voted], step[voted]] += 1
        lead = votes.argmax(axis=1)
        stop = active & voted & (softmax(beta * votes, axis=1)[rows, lead] >= pi)
        outcome[stop] = lead[stop] == full[stop]
        active &= ~stop
    return outcome


def breakpoints(ordered, l, pi):
    """Wszystkie beta, przy których któryś stan (prefiks) którejś próbki zaczyna stopować:
    pierwiastki sum_j exp(-beta d_j) = (1 - pi) / pi (brentq), raz dla każdego różnego
    zestawu przewag d_j lidera nad rywalami."""
    counts = np.cumsum(np.stack([ordered == c for c in range(l)], axis=2), axis=0)
    states = {tuple(np.sort(v)[::-1]) for v in counts.reshape(-1, l)}
    return np.array(sorted({root_beta(v, pi) for v in states} - {np.inf}))


def assert_calibrated(ordered, l, pi, beta):
    """Zgodność naiwnej symulacji >= pi przy beta i przy każdym progu poniżej, a wynik
    kalibracji jest ten sam co tuż pod pierwszym progiem ze zgodnością < pi (albo nad
    ostatnim, gdy takiego nie ma): większej beta o tym samym wyniku nie ma."""
    up = 1 + 1e-7                                       # próg "włącznie", mimo zaokrągleń
    bps = breakpoints(ordered, l, pi)
    agreement = np.array([naive_outcomes(ordered, l, pi, b * up).mean() for b in bps])
    assert naive_outcomes(ordered, l, pi, beta).mean() >= pi
    assert np.all(agreement[bps < beta] >= pi)
    bad = bps[agreement < pi]
    edge = bad[0] / up if len(bad) else bps[-1] * up
    np.testing.assert_array_equal(naive_outcomes(ordered, l, pi, beta),
                                  naive_outcomes(ordered, l, pi, edge))


@pytest.mark.parametrize("l,pi,seed", [(2, 0.9, 0), (3, 0.8, 1), (3, 0.9, 2), (2, 0.75, 3)])
def test_calibrate_beta_brute_force(l, pi, seed):
    """Małe losowe trajektorie (z brakami -1) spełniają assert_calibrated."""
    rng = np.random.default_rng(seed)
    n, steps = 60, 11
    p = rng.dirichlet(np.ones(l) * 0.7, size=n)
    ordered = np.array([[rng.choice(l, p=p[i]) for i in range(n)] for _ in range(steps)])
    ordered[rng.random(ordered.shape) < 0.2] = -1
    ordered[0] = rng.integers(0, l, n)                  # każda próbka ma choć jeden głos
    assert_calibrated(ordered, l, pi, calibrate_beta(ordered, l, pi))


def test_calibrate_beta_by_hand():
    """pi = 0.75, dwie klasy: stan o przewadze d stopuje od beta = ln 3 / d. Próbka A (same
    zera) ma progi ln 3, ln 3 / 2, ln 3 / 3, ln 3 / 4, zawsze zgodna. Próbka B (1, 0, 0, 1)
    kończy remisem 2:2, więc pełne głosowanie daje klasę 0 (niższy indeks), a jedyny próg
    ln 3 (stop po pierwszym głosie, na klasę 1) jest niezgodny. Próbka C ma jeden głos (1)
    między brakami, próg ln 3, zgodna. Od beta = ln 3 zgodność 2/3 < 0.75, poniżej 1, więc
    beta tuż pod ln 3. Same próbki A: żaden próg nie jest zły, więc beta tuż nad
    największym, ln 3 (stop po pierwszym głosie)."""
    ordered = np.array([[0, 1, -1],
                        [0, 0, 1],
                        [0, 0, -1],
                        [0, 1, -1]])
    beta = calibrate_beta(ordered, 2, 0.75)
    assert beta == pytest.approx(math.log(3), rel=1e-6) and beta < math.log(3)
    beta = calibrate_beta(np.zeros((4, 3), dtype=int), 2, 0.75)
    assert beta == pytest.approx(math.log(3), rel=1e-6) and beta > math.log(3)


def test_cp_bound_definition():
    """bound="cp": górna granica U Cloppera-Pearsona <= 1 - pi <=> P(Binom(n, 1 - pi) <= d)
    <= 1 - CP_LEVEL (dystrybuanta maleje z p; definicja przedziału)."""
    n, pi = 400, 0.95
    d = np.arange(0, 41)
    want = binom.cdf(d, n, 1 - pi) <= 1 - CP_LEVEL
    np.testing.assert_array_equal(allowed(d, n, pi, "cp"), want)
    assert want.any() and not want.all()
    np.testing.assert_array_equal(allowed(d, n, pi, "point"), d <= 20)


def test_urn_trajectories_composition():
    """Każda kolumna to T kul; liczby kul każdej klasy różnią się od T * udział o mniej niż 1
    i sumują do T (metoda największych reszt), a kolejność kul nie jest posortowana."""
    votes = np.array([[3, 1, 0], [1, 1, 1], [0, 7, 2], [5, 0, 0]])
    traj = urn_trajectories(votes, 50, np.random.default_rng(0))
    assert traj.shape == (50, 4)
    counts = vote_counts(traj, 3)
    ideal = 50 * votes / votes.sum(axis=1, keepdims=True)
    assert np.all(np.abs(counts - ideal) < 1)
    np.testing.assert_array_equal(counts.sum(axis=1), 50)
    assert np.any(np.diff(traj[:, 2]) < 0)


@pytest.mark.parametrize("data,order", [("binary", "fixed"), ("three", "fixed"),
                                        ("three", "shuffled")])
def test_val_calibration(request, data, order):
    """calib="val", bound="point", kolejność lasu albo order="shuffled" (jedna permutacja
    default_rng(seed).permutation(T), docs/Opcje wspólne): trajektorie walidacyjne (sklearn)
    w tej kolejności spełniają assert_calibrated. Predykcja metody na tym zbiorze zgadza się
    z hard votingiem wszystkich drzew na co najmniej części pi próbek i przerywa wcześnie."""
    case = request.getfixturevalue(data)
    pi, seed = 0.9, 5
    method = SoftmaxStop(pi=pi, calib="val", order=order, seed=seed).fit(
        case.rf, X_val=case.X_val, y_val=case.y_val)
    perm = np.random.default_rng(seed).permutation(T) if order == "shuffled" else np.arange(T)
    ordered = tree_preds(case.rf, case.X_val)[perm]
    assert_calibrated(ordered, len(case.rf.classes_), pi, method.inv_temp)
    y, n_used = method.predict_batch(case.X_val)
    assert (y == hard_vote(case.rf, case.X_val)).mean() >= pi
    assert n_used.mean() < 0.9 * T


def test_parameter_checks():
    with pytest.raises(ValueError, match="pi"):
        SoftmaxStop(pi=0.5)
    with pytest.raises(ValueError, match="pi"):
        SoftmaxStop(pi=1.0)
    with pytest.raises(ValueError, match="beta"):
        SoftmaxStop(beta=0.0)
    with pytest.raises(ValueError, match="calib and bound"):
        SoftmaxStop(beta=1.0, bound="cp")
