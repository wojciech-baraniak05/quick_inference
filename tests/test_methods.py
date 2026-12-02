"""Metody klasyfikacyjne (quick_inference.methods): FastTree i pętle, IB pruning, HYPER, GLEE, margines,
metoda własna i głosy out-of-bag. Każda reguła stopu jest porównana z wzorem liczonym
niezależnie od kodu albo z zależnością opisaną w docs/ / CHANGELOG.md."""
import math
from itertools import product

import numpy as np
import pytest
from conftest import (T, all_vote_states, check_batch_equals_online, full_vote,
                      tree_index_predictions)
from scipy.stats import betabinom, binom, norm
from sklearn.ensemble import RandomForestClassifier

from quick_inference.paths import TABLE_DIR
from quick_inference.methods import (FullVoting, Glee, Hyper, IBPruning, MarginEarlyStop, MarginPi,
                                     MarginWorstCase, Own, SklearnRF, build_method, generate_table,
                                     ib_pruning)
from quick_inference.methods.base import array_key, fast_trees, forest_memo
from quick_inference.methods.glee import alpha_from_pi, default_min_votes, glee_table
from quick_inference.methods.base import check_multiclass, stop_top, stop_top_one
from quick_inference.methods.hyper import (MAX_CELLS, hyper_table, leader_weights, prior_from_votes,
                                           smooth_valid, stop_hyper, stop_hyper_subsets,
                                           stop_hyper_top, subset_keys, subset_priors,
                                           subset_tables, topk_prior, topk_table, uniform_prior)
from quick_inference.methods.ib_pruning import (fit_table, load_table, p_same, sorted_states,
                                                stop_ib, stop_ib_one, table_shape)
from quick_inference.methods.margin import (agreement_curve, calibration_predictions, margin_drop,
                                            margin_stats, n_trees_for_agreement,
                                            n_trees_for_quantile, n_trees_from_margin, trees_needed,
                                            vote_margin, votes_from_predictions)
from quick_inference.methods.oob import oob_predictions, oob_votes, sample_rows
from quick_inference.methods.validation import val_predictions, val_votes


# ---------------------------------------------------------------------------------------
# base.py, voting.py, oob.py
# ---------------------------------------------------------------------------------------

def test_fast_tree_matches_sklearn(three):
    X = three.X_test
    for tree, exp in zip(fast_trees(three.rf), tree_index_predictions(three.rf, X)):
        np.testing.assert_array_equal(tree.predict(np.asarray(X, dtype=np.float32)), exp)


@pytest.mark.parametrize("bad", [np.zeros(8), np.zeros((3, 7))])
def test_x32_rejects_wrong_shape(binary, bad):
    # FastTree nie waliduje wejścia: zły kształt bez tej kontroli daje śmieciowe wyniki
    with pytest.raises(ValueError, match="expected"):
        FullVoting().fit(binary.rf).predict_batch(bad)


def test_full_voting_equals_direct_vote(three):
    y, n = check_batch_equals_online(FullVoting().fit(three.rf), three.X_test)
    np.testing.assert_array_equal(y, full_vote(three.rf, three.X_test))
    assert (n == T).all()
    assert y.dtype == three.rf.classes_.dtype       # etykiety, a nie indeksy klas


@pytest.mark.parametrize("case", ["binary", "three"])
def test_sklearn_rf_equals_rf_predict(case, request):
    """rf_sklearn liczy soft voting na FastTree, a nie przez rf.predict_proba: wynik musi być
    ten sam (etykiety dokładnie, rozkład do błędu zaokrągleń, w praktyce bitowo)."""
    c = request.getfixturevalue(case)
    m = SklearnRF().fit(c.rf)
    y, n = check_batch_equals_online(m, c.X_test)
    np.testing.assert_array_equal(y, c.rf.predict(c.X_test))
    assert (n == T).all() and y.dtype == c.rf.classes_.dtype
    _, _, proba = m.predict_votes_batch(c.X_test)
    np.testing.assert_allclose(proba, c.rf.predict_proba(c.X_test), rtol=1e-12, atol=0)
    _, _, one = m.predict_votes_one(c.X_test[:1])
    np.testing.assert_allclose(one, c.rf.predict_proba(c.X_test[:1])[0], rtol=1e-12, atol=0)


def test_shuffled_order_does_not_modify_shared_tree_list(binary):
    shared = list(fast_trees(binary.rf))
    m = IBPruning(pi=0.95, order="shuffled", seed=3).fit(binary.rf)
    assert fast_trees(binary.rf) == shared          # lista wspólna dla innych metod bez zmian
    assert m.trees != shared and sorted(map(id, m.trees)) == sorted(map(id, shared))


def test_oob_votes_equal_direct_computation(three):
    """oob_votes korzysta z rf._get_estimators_indices (prywatne); porównanie z publicznym
    estimators_samples_ wyłapie zmianę w nowej wersji scikit-learn."""
    n = len(three.X_train)
    pred = tree_index_predictions(three.rf, three.X_train)
    expected = np.zeros((n, 3), dtype=int)
    for p, in_bag in zip(pred, three.rf.estimators_samples_):
        oob = np.bincount(in_bag, minlength=n) == 0
        expected[np.flatnonzero(oob), p[oob]] += 1
    np.testing.assert_array_equal(oob_votes(three.rf, three.X_train, None), expected)
    rows = sample_rows(three.rf, three.X_train, 100, seed=0)
    np.testing.assert_array_equal(oob_votes(three.rf, three.X_train, 100), expected[rows])


# ---------------------------------------------------------------------------------------
# IB pruning (ib_pruning.py)
# ---------------------------------------------------------------------------------------

@pytest.fixture
def table_dir(tmp_path, monkeypatch):
    """generate_table i dobór tablicy w fit() piszą/czytają w katalogu tymczasowym."""
    monkeypatch.setattr(ib_pruning, "TABLE_DIR", tmp_path)
    return tmp_path


@pytest.mark.parametrize("t0, t1, T_", [(3, 1, 11), (0, 0, 9), (2, 7, 25),
                                        (2, 2, 10), (3, 1, 12)])     # parzyste T: remis możliwy
def test_ib_p_same_matches_beta_binomial(t0, t1, T_):
    """Dla dwóch klas urna Polyi z jednostajnym a priori daje rozkład beta-dwumianowy
    pozostałych głosów: niezależne sprawdzenie rekurencji (także remisu jako przegranej)."""
    rest = T_ - t0 - t1
    k = np.arange(rest + 1)                         # głosy lidera wśród pozostałych
    lead, other = max(t0, t1), min(t0, t1)
    pmf = betabinom.pmf(k, rest, lead + 1, other + 1)
    expected = pmf[(lead + k) > (other + rest - k)].sum()
    assert p_same((t0, t1), T_) == pytest.approx(expected, abs=1e-12)


def test_ib_stored_table_matches_regenerated(table_dir):
    """Plik z repozytorium jest tym, co liczy generate_table (zmiana rekurencji albo
    konwencji remisu rozjechałaby oba)."""
    stored = load_table(TABLE_DIR / "T51_L2_pi95.npz")   # plik gęsty, przycięty
    fresh = load_table(generate_table(51, 2, 0.95))
    np.testing.assert_array_equal(fresh.threshold, stored.threshold)
    assert stored.pi == fresh.pi == 0.95
    assert (stored.T, stored.l) == (fresh.T, fresh.l) == (51, 2)


def test_ib_generated_table_is_minimal_threshold(table_dir):
    """threshold[rest] = najmniejsze t1 >= t2, przy którym p_same >= pi (T + 1: brak),
    a reguła jest monotoniczna w t1 (inaczej sam próg nie wystarczałby do decyzji).
    Tablica ma kształt (T//2+1, T//3+1): t_2 <= T/2, t_3 <= T/3."""
    T_, pi = 13, 0.9
    threshold = load_table(generate_table(T_, 3, pi)).threshold
    assert threshold.shape == table_shape(T_, 3) == (7, 5)
    for t2 in range(T_ // 2 + 1):
        for t3 in range(min(t2, T_ // 3) + 1):
            ok = [t1 for t1 in range(t2, T_ - t2 - t3 + 1) if p_same((t1, t2, t3), T_) >= pi]
            assert threshold[t2, t3] == (ok[0] if ok else T_ + 1)
            if ok:
                assert ok == list(range(ok[0], T_ - t2 - t3 + 1))


@pytest.mark.parametrize("T_, l", [(1, 2), (10, 2), (11, 3), (12, 3), (13, 4), (9, 5)])
def test_ib_sorted_states_are_exactly_the_readable_cells(T_, l):
    """sorted_states = posortowane krotki rywali z jakimkolwiek liderem t_1 >= t_2 i sumą <= T;
    wszystkie mieszczą się w table_shape (t_k <= T // k)."""
    states = list(sorted_states(T_, l))
    expected = [rest for rest in product(range(T_ + 1), repeat=l - 1)
                if list(rest) == sorted(rest, reverse=True) and rest[0] + sum(rest) <= T_]
    assert sorted(states) == expected and len(states) == len(set(states))
    box = table_shape(T_, l)
    assert all(t < n for rest in states for t, n in zip(rest, box))
    # każdy posortowany stan głosowania (także z liderem) indeksuje komórkę w pudełku
    for votes in product(range(T_ + 1), repeat=l):
        if sum(votes) <= T_:
            rest = sorted(votes, reverse=True)[1:]
            assert all(t < n for t, n in zip(rest, box))


def test_ib_dense_table_cropped_to_box(three, table_dir):
    """Stara gęsta tablica (T+1,)^(l-1) działa jak tablica w kształcie pudełka."""
    T3 = 11
    box = load_table(generate_table(T3, 3, 0.9)).threshold
    dense = np.full((T3 + 1, T3 + 1), T3 + 1, dtype=box.dtype)
    dense[: box.shape[0], : box.shape[1]] = box
    np.testing.assert_array_equal(fit_table(dense, T3, 3), box)
    np.testing.assert_array_equal(fit_table(box, T3, 3), box)
    # las 3-klasowy: tablica gęsta podana wprost = tablica z pliku
    path = generate_table(T, 3, 0.95)
    from_file = IBPruning(table=path).fit(three.rf)
    stored = load_table(path).threshold
    dense = np.full((T + 1, T + 1), T + 1, dtype=stored.dtype)
    dense[: stored.shape[0], : stored.shape[1]] = stored
    direct = IBPruning(threshold=dense, pi=0.95).fit(three.rf)
    assert direct.threshold.shape == table_shape(T, 3)
    for a, b in zip(from_file.predict_batch(three.X_test), direct.predict_batch(three.X_test)):
        np.testing.assert_array_equal(a, b)


def test_ib_table_for_other_forest_rejected(binary, three, table_dir):
    with pytest.raises(ValueError, match="table is for T=501"):
        IBPruning(table=TABLE_DIR / "T501_L2_pi98.npz").fit(binary.rf)
    with pytest.raises(ValueError, match="l=2"):        # tablica binarna, las 3-klasowy
        IBPruning(table=TABLE_DIR / "T51_L2_pi95.npz").fit(three.rf)
    # T - 1 daje ten sam kształt pudełka co T: o odrzuceniu decyduje T zapisane w pliku
    path = generate_table(T - 1, 2, 0.95)
    assert table_shape(T - 1, 2) == table_shape(T, 2)
    with pytest.raises(ValueError, match=f"table is for T={T - 1}"):
        IBPruning(table=path).fit(binary.rf)
    with pytest.raises(ValueError, match="does not fit"):    # zły kształt podany wprost
        IBPruning(threshold=np.zeros(T), pi=0.95).fit(binary.rf)


@pytest.mark.parametrize("order", ["fixed", "shuffled"])
def test_ib_batch_equals_online(binary, order):
    m = IBPruning(pi=0.95, order=order, seed=1).fit(binary.rf)
    _, n = check_batch_equals_online(m, binary.X_test)
    assert ((n >= 1) & (n <= T)).all()
    assert n.mean() < T / 2                         # wczesny stop naprawdę działa


@pytest.mark.parametrize("order", ["fixed", "random"])
def test_ib_samples_that_used_all_trees_equal_full_voting(binary, order):
    y, n = IBPruning(pi=0.95, order=order, seed=0).fit(binary.rf).predict_batch(binary.X_test)
    full = full_vote(binary.rf, binary.X_test)
    np.testing.assert_array_equal(y[n == T], full[n == T])
    assert (y == full).mean() >= 0.95 - 0.03        # agree_full blisko pi


def test_ib_stopped_sample_has_settled_vote(binary):
    """Pętla batch: po n_used drzewach stan głosów spełnia regułę, a po n_used - 1 jeszcze nie."""
    m = IBPruning(pi=0.95).fit(binary.rf)
    y, n = m.predict_batch(binary.X_test)
    pred = np.stack([t.predict(m._X32(binary.X_test)) for t in m.trees])
    for i in range(len(y)):
        votes = np.bincount(pred[: n[i], i], minlength=2)
        assert binary.rf.classes_[votes.argmax()] == y[i]
        if n[i] < T:
            assert stop_ib_one(votes, m.threshold)
        prev = np.bincount(pred[: n[i] - 1, i], minlength=2)
        assert n[i] == 1 or not stop_ib_one(prev, m.threshold)


def test_ib_pair_equals_full_for_two_classes(binary):
    full = IBPruning(pi=0.95).fit(binary.rf).predict_batch(binary.X_test)
    pair = IBPruning(pi=0.95, multiclass="pair").fit(binary.rf).predict_batch(binary.X_test)
    np.testing.assert_array_equal(full[0], pair[0])
    np.testing.assert_array_equal(full[1], pair[1])


# ---------------------------------------------------------------------------------------
# HYPER (hyper.py)
# ---------------------------------------------------------------------------------------

def hyper_brute_force_stop(t: np.ndarray, prior: np.ndarray, pi: float) -> bool:
    """Stop wprost z modelu urny (wzór 3 artykułu): posterior składu ∝ ∏ C(T_i, t_i) · P(T);
    stop, gdy P(lider ściśle wygra pełne głosowanie) >= pi albo reszta głosów nic nie zmieni."""
    l, T_ = len(t), prior.shape[0] - 1
    c = int(np.argmax(t))                           # remis -> niższy indeks, jak _leader
    if t[c] - np.delete(t, c).max() > T_ - int(t.sum()):
        return True
    g = h = 0.0
    for head in product(range(T_ + 1), repeat=l - 1):
        comp = (*head, T_ - sum(head))
        if comp[-1] < 0 or any(ci < ti for ci, ti in zip(comp, t)):
            continue
        w = prior[head] * np.prod([math.comb(ci, int(ti)) for ci, ti in zip(comp, t)])
        h += w
        if comp[c] > max(np.delete(comp, c)):
            g += w
    return h > 0 and g >= pi * h


def test_hyper_smoothing_keeps_prior_nonnegative_and_mass_mode_keeps_mass():
    rng = np.random.default_rng(1)
    hist = np.zeros((52, 52))
    valid = np.indices(hist.shape).sum(axis=0) <= 51
    cells = np.argwhere(valid)
    for i, j in cells[rng.choice(len(cells), 200)]:
        hist[i, j] += rng.integers(1, 50)
    hist[51, 0] = hist[0, 51] = 1000                # jednomyślne składy przy brzegu
    mass = smooth_valid(hist, valid, 5, "mass")
    assert mass.sum() == pytest.approx(hist.sum())
    for out in (mass, smooth_valid(hist, valid, 5, "mean")):
        assert (out >= 0).all()                     # ujemne wartości dawały nan w tablicy
        assert (out[~valid] == 0).all()


def test_hyper_uniform_prior_table_equals_ib_table():
    """Jednostajne a priori = IB pruning: ta sama decyzja w każdym stanie głosowania."""
    ib, pi, _, _ = load_table("T51_L2_pi95.npz")
    votes = all_vote_states(T, 2)
    assert len(votes) == 1325                       # liczba stanów z CHANGELOG.md
    np.testing.assert_array_equal(stop_hyper(votes, hyper_table(uniform_prior(T, 2), pi)),
                                  stop_ib(votes, ib))


@pytest.mark.parametrize("sparse", [False, True])
def test_hyper_table_matches_brute_force_three_classes(sparse):
    T_, pi = 12, 0.9
    rng = np.random.default_rng(5)
    prior = rng.random((T_ + 1, T_ + 1))
    if sparse:
        prior[rng.random(prior.shape) < 0.7] = 0
    prior[np.indices(prior.shape).sum(axis=0) > T_] = 0
    prior /= prior.sum()
    votes = all_vote_states(T_, 3)
    assert len(votes) == 363
    expected = np.array([hyper_brute_force_stop(v, prior, pi) for v in votes])
    np.testing.assert_array_equal(stop_hyper(votes, hyper_table(prior, pi)), expected)


@pytest.mark.parametrize("k", [2, 3])
def test_hyper_topk_table_requires_strict_lead(k):
    prior = topk_prior(np.random.default_rng(3).integers(0, 15, size=(300, 4)), T, k)
    threshold = topk_table(prior, 0.9)
    lead = np.indices(prior.shape[1:]).max(axis=0) + 1
    assert (threshold >= lead).all()                # remis w głosach nigdy nie zatrzymuje
    assert not stop_hyper_top(np.array([[5, 5, 0, 0], [0, 7, 7, 1], [9, 2, 9, 9]]),
                              threshold, k).any()


def test_hyper_fit_validates_calibration_data(binary):
    with pytest.raises(ValueError, match="training data"):
        Hyper(pi=0.95).fit(binary.rf)
    with pytest.raises(ValueError, match="validation set"):
        Hyper(pi=0.95, calib="val").fit(binary.rf, binary.X_train, binary.y_train)
    # pomyłkowo podany inny zbiór: indeksy bootstrapu nie pasowałyby do wierszy
    with pytest.raises(ValueError, match="trained on"):
        Hyper(pi=0.95).fit(binary.rf, binary.X_test)
    rf = RandomForestClassifier(n_estimators=5, bootstrap=False, random_state=0)
    rf.fit(binary.X_train, binary.y_train)
    with pytest.raises(ValueError, match="bootstrap=True"):
        Hyper(pi=0.95).fit(rf, binary.X_train)
    Hyper(pi=0.95, calib="val").fit(rf, X_val=binary.X_val)    # z val bootstrap niepotrzebny


def test_hyper_too_many_states_rejected_but_pair_works(five):
    assert (T + 1) ** 4 > MAX_CELLS
    with pytest.raises(ValueError, match="too many states"):
        Hyper(pi=0.95).fit(five.rf, five.X_train)
    m = Hyper(pi=0.95, multiclass="pair").fit(five.rf, five.X_train)
    _, n = check_batch_equals_online(m, five.X_test)
    assert n.mean() < T


def test_hyper_balanced_prior_protects_rare_class():
    """98% próbek jednomyślnie dla klasy 0, 2% z przewagą klasy 1: przy zwykłym a priori klasa 0
    staje po pierwszym głosie, przy prior_balance="balanced" każda klasa prowadząca waży tyle
    samo i jeden głos już nie wystarcza."""
    rng = np.random.default_rng(0)
    k = rng.binomial(T, 0.65, 20)
    votes = np.vstack([np.column_stack([np.full(980, T), np.zeros(980, int)]),
                       np.column_stack([T - k, k])])
    w = leader_weights(votes, "balanced")
    assert w[:980].sum() == pytest.approx(1) and w[980:].sum() == pytest.approx(1)
    assert (leader_weights(votes) == 1).all()
    plain = hyper_table(prior_from_votes(votes, T), 0.98)
    bal = hyper_table(prior_from_votes(votes, T, balance="balanced"), 0.98)
    assert plain[0, 0] <= 1 < bal[0, 0]
    assert (bal[0] >= plain[0]).all()
    pair_bal = topk_table(topk_prior(votes, T, 2, balance="balanced"), 0.98)
    assert pair_bal[0, 0] == bal[0, 0]              # dwie klasy: pair = full


def test_hyper_balanced_variant(binary):
    m = Hyper(pi=0.95, prior_balance="balanced")
    assert m.name == "HYPER_pi95_bal"
    assert Own(pi=0.95, prior_balance="balanced").name == "OWN_lam0.5_pi95_bal"
    check_batch_equals_online(m.fit(binary.rf, binary.X_train), binary.X_test)
    with pytest.raises(ValueError, match="prior_balance"):
        Hyper(prior_balance="classes")


@pytest.mark.parametrize("multiclass, calib", [("full", "oob"), ("pair", "val")])
def test_hyper_three_classes_table_is_valid_and_stops_early(three, multiclass, calib):
    """Regresja błędu z CHANGELOG.md: ujemne ~1e-20 po wygładzaniu dawały nan w tablicy
    i HYPER przy 3 klasach przestawał przerywać (352 zamiast 47 drzew z 501)."""
    m = Hyper(pi=0.95, multiclass=multiclass, calib=calib).fit(
        three.rf, three.X_train, three.y_train, three.X_val, three.y_val)
    assert np.isfinite(m.prior).all() and (m.prior >= 0).all()
    y, n = check_batch_equals_online(m, three.X_test)
    assert n.mean() < 0.6 * T
    full = full_vote(three.rf, three.X_test)
    assert (y == full).mean() >= 0.9
    np.testing.assert_array_equal(y[n == T], full[n == T])


def test_hyper_pair_equals_full_for_two_classes_and_odd_T(binary):
    """CHANGELOG.md: dla dwóch klas i nieparzystego T reguła pary daje to samo co pełna tablica."""
    full = Hyper(pi=0.95).fit(binary.rf, binary.X_train).predict_batch(binary.X_test)
    pair = Hyper(pi=0.95, multiclass="pair").fit(binary.rf, binary.X_train).predict_batch(
        binary.X_test)
    np.testing.assert_array_equal(full[0], pair[0])
    np.testing.assert_array_equal(full[1], pair[1])


# ---------------------------------------------------------------------------------------
# GLEE (glee.py)
# ---------------------------------------------------------------------------------------

def glee_stop(t1: int, t2: int, m: int, alpha: float, min_votes: int, fpc: bool,
              one_sided: bool) -> bool:
    """Reguła z rozdz. II-C artykułu COMET, liczona skalarnie dla jednego stanu."""
    n = t1 + t2
    if n < min_votes or n == 0 or n > m:
        return False
    p = t1 / n
    z = norm.ppf(1 - (alpha if one_sided else alpha / 2))
    delta = z * math.sqrt(p * (1 - p) / n)
    if fpc and n > 0.05 * m:
        delta *= math.sqrt((m - n) / (m - 1))
    return p - delta > 0.5


def test_glee_alpha_and_default_min_votes():
    # 1 - 0.99 = 0.010000000000000009 bez zaokrąglenia
    assert [alpha_from_pi(p) for p in (0.99, 0.98, 0.999)] == [0.01, 0.02, 0.001]
    assert [default_min_votes(alpha_from_pi(p)) for p in (0.95, 0.99, 0.999, 0.9999)] == [
        15, 15, 30, 45]


@pytest.mark.parametrize("m", [51, 501])
@pytest.mark.parametrize("alpha", [0.05, 0.001])
@pytest.mark.parametrize("fpc, one_sided", [(True, True), (False, False)])
def test_glee_table_equals_formula(m, alpha, fpc, one_sided):
    min_votes = default_min_votes(alpha)
    threshold = glee_table(m, alpha, None, fpc, one_sided)
    assert len(threshold) == m // 2 + 1
    for t2 in range(0, m // 2 + 1, max(1, m // 60)):
        for t1 in range(t2, m - t2 + 1):
            expected = glee_stop(t1, t2, m, alpha, min_votes, fpc, one_sided)
            assert (t1 >= threshold[t2]) == expected, (t1, t2)


def test_glee_no_stop_before_min_votes(five):
    _, n = check_batch_equals_online(Glee(pi=0.95, order="fixed").fit(five.rf), five.X_test)
    assert n.min() >= 15
    assert n.mean() < T


def test_glee_min_votes_counts_all_trees(three):
    """Artykuł: minimum dotyczy wszystkich odpytanych drzew, także głosów trzeciej klasy."""
    m = Glee(pi=0.95, order="fixed").fit(three.rf)
    assert m.n_min == 15
    votes = np.array([[12, 1, 2], [12, 1, 0], [14, 0, 0], [15, 0, 0]])
    assert m._stop_batch(votes).tolist() == [True, False, False, True]
    assert [m._stop_one(v) for v in votes] == [True, False, False, True]


@pytest.mark.parametrize("alpha, one_sided", [(0.02, True), (0.05, False), (0.001, True)])
def test_glee_exact_interval(alpha, one_sided):
    """interval="exact": stop, gdy P(Bin(t_1 + t_2, 1/2) >= t_1) < alpha (Clopper-Pearson)."""
    a = alpha if one_sided else alpha / 2
    threshold = glee_table(T, alpha, None, one_sided=one_sided, interval="exact")
    for t2 in range(T // 2 + 1):
        for t1 in range(t2, T - t2 + 1):
            expected = t1 > 0 and binom.sf(t1 - 1, t1 + t2, 0.5) < a
            assert (t1 >= threshold[t2]) == expected, (t1, t2)
    # głosy jednomyślne: minimum wynika z poziomu ufności, nie z min_votes
    assert threshold[0] == int(np.floor(np.log(a) / np.log(0.5))) + 1


def test_glee_exact_variant(binary):
    assert Glee(pi=0.98, interval="exact").name == "GLEE_pi98_cp_rand"
    m = Glee(pi=0.98, interval="exact", order="fixed").fit(binary.rf)
    _, n = check_batch_equals_online(m, binary.X_test)
    assert m.n_min == 1 and n.min() == 6            # 0.5^6 < 0.02 <= 0.5^5
    wald = Glee(pi=0.98, order="fixed").fit(binary.rf).predict_batch(binary.X_test)[1]
    assert n.mean() < wald.mean()
    with pytest.raises(ValueError, match="interval"):
        Glee(interval="wilson")


def test_glee_random_order_reproducible_and_agrees_with_full(binary):
    a = Glee(pi=0.95).fit(binary.rf).predict_batch(binary.X_test)
    b = Glee(pi=0.95).fit(binary.rf).predict_batch(binary.X_test)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    full = full_vote(binary.rf, binary.X_test)
    np.testing.assert_array_equal(a[0][a[1] == T], full[a[1] == T])
    assert (a[0] == full).mean() >= 0.93


def test_glee_soft_name_and_exact_rejected():
    assert Glee(pi=0.98, voting="soft").name == "GLEE_pi98_soft_rand"
    with pytest.raises(ValueError, match="exact"):
        Glee(voting="soft", interval="exact")
    with pytest.raises(ValueError, match="voting"):
        Glee(voting="mean")


@pytest.mark.parametrize("order", ["fixed", "random"])
def test_glee_soft_equals_hard_for_one_hot_trees(binary, order):
    """Drzewa bez ograniczenia głębokości mają czyste liście (prawdopodobieństwa 0/1), więc
    przy 2 klasach soft voting to dokładnie głosy: ta sama reguła i te same wyniki."""
    rf = RandomForestClassifier(n_estimators=T, random_state=0).fit(binary.X_train,
                                                                    binary.y_train)
    hard = Glee(pi=0.95, order=order).fit(rf).predict_batch(binary.X_test)
    soft = Glee(pi=0.95, order=order, voting="soft").fit(rf).predict_batch(binary.X_test)
    np.testing.assert_array_equal(hard[0], soft[0])
    np.testing.assert_array_equal(hard[1], soft[1])


def test_glee_soft_two_classes_matches_formula(binary):
    """2 klasy: stop po n drzewach, gdy p - z s / sqrt(n) * fpc > 0.5, gdzie p to średnie
    prawdopodobieństwo lidera, a s^2 wariancja z próby (dzielnik n); liczone wprost
    z DecisionTreeClassifier.predict_proba, niezależnie od FastTree."""
    m = Glee(pi=0.95, order="fixed", voting="soft").fit(binary.rf)
    y, n = m.predict_batch(binary.X_test)
    proba = np.stack([e.predict_proba(binary.X_test) for e in binary.rf.estimators_])
    z = norm.ppf(0.95)
    for i in range(len(y)):
        expected = T
        for k in range(15, T + 1):
            p = proba[:k, i, :]
            lead = int(p.mean(axis=0).argmax())
            delta = z * p[:, lead].std() / math.sqrt(k)
            if k > 0.05 * T:
                delta *= math.sqrt((T - k) / (T - 1))
            if p[:, lead].mean() - delta > 0.5:
                expected = k
                break
        assert n[i] == expected
        assert y[i] == binary.rf.classes_[proba[:n[i], i, :].mean(axis=0).argmax()]


@pytest.mark.parametrize("order", ["fixed", "shuffled"])
def test_glee_soft_batch_equals_online_and_proba(three, order):
    m = Glee(pi=0.95, order=order, seed=2, voting="soft").fit(three.rf)
    y, n = check_batch_equals_online(m, three.X_test)
    assert n.min() >= 15 and n.mean() < T
    proba = m.predict_proba_batch(three.X_test)
    np.testing.assert_allclose(proba.sum(axis=1), 1)
    np.testing.assert_array_equal(three.rf.classes_[proba.argmax(axis=1)], y)


# ---------------------------------------------------------------------------------------
# Margines (margin.py)
# ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("l", [2, 5])
def test_margin_drop_equals_brute_force(l):
    rng = np.random.default_rng(l)
    pred = rng.integers(0, l, size=(15, 40))
    pred[rng.random(pred.shape) < 0.4] = -1         # drzewo widziało próbkę: brak głosu
    pred[:3] = rng.integers(0, l, size=(3, 40))     # co najmniej trzy głosy na próbkę
    y = rng.integers(0, l, 40)
    result = margin_drop(pred, y, l)
    base = vote_margin(votes_from_predictions(pred, l), y)
    for i in range(len(pred)):
        voting = pred[i] >= 0
        mg = vote_margin(votes_from_predictions(np.delete(pred, i, axis=0), l), y)
        expected = (base - mg)[voting].mean() if voting.any() else -np.inf
        assert result[i] == pytest.approx(expected)


@pytest.mark.parametrize("mu, sigma, k, expected", [
    (0.5, 0.2, 0.0, 26),        # 51 * 0.5 = 25.5 -> w górę
    (0.5, 0.2, -10, 1),         # ujemne -> co najmniej jedno drzewo
    (0.9, 0.2, 5, T),           # ponad 1 -> wszystkie
])
def test_margin_n_trees(mu, sigma, k, expected):
    assert n_trees_from_margin(T, mu, sigma, k) == expected


def test_margin_calibration_maps_labels_to_indices(three):
    pred, y = calibration_predictions(three.rf, three.X_train, three.y_train, None)
    # te same głosy co oob_votes (wiersze z co najmniej dwoma drzewami out-of-bag)
    votes = oob_votes(three.rf, three.X_train)
    ok = votes.sum(axis=1) >= 2
    np.testing.assert_array_equal(votes_from_predictions(pred, 3), votes[ok])
    # indeksy klas, a nie etykiety 3, 7, 10
    np.testing.assert_array_equal(y, np.searchsorted(three.rf.classes_, three.y_train)[ok])


@pytest.mark.parametrize("ranking", ["mean_d_m", "accuracy", "none"])
def test_margin_predicts_with_first_n_star_ranked_trees(five, ranking):
    m = MarginEarlyStop(k=-0.5, ranking=ranking).fit(five.rf, five.X_train, five.y_train)
    y, n = check_batch_equals_online(m, five.X_test)
    assert (n == m.n_star).all() and 1 <= m.n_star <= T
    np.testing.assert_array_equal(y, full_vote(five.rf, five.X_test, m.ranking_order[: m.n_star]))
    assert sorted(m.ranking_order) == list(range(T))        # ranking to permutacja drzew


def test_margin_n_star_monotone_in_k_and_large_k_is_full_voting(three):
    m = MarginEarlyStop(k=0).fit(three.rf, three.X_train, three.y_train)
    name = m.name
    n_stars = [m.set_k(k).n_star for k in (-3, -1, -0.5, 0, 0.5, 1, 3)]
    assert n_stars == sorted(n_stars)
    m.set_k(100)
    assert m.n_star == T and m.name == name         # set_k nie zmienia nazwy
    y, _ = m.predict_batch(three.X_test)
    np.testing.assert_array_equal(y, full_vote(three.rf, three.X_test))


# MarginPi (wariant własny): N* z krzywej zgodności z pełnym lasem

@pytest.mark.parametrize("l", [2, 4])
def test_agreement_curve_equals_brute_force(l):
    rng = np.random.default_rng(10 + l)
    pred = rng.integers(0, l, size=(25, 60))
    pred[rng.random(pred.shape) < 0.6] = -1         # dużo braków: część próbek bez głosów
    order = rng.permutation(len(pred))
    full = votes_from_predictions(pred, l).argmax(axis=1)
    result = agreement_curve(pred, order, l)
    for n in range(1, len(pred) + 1):
        votes = votes_from_predictions(pred[order[:n]], l)
        agree = (votes.argmax(axis=1) == full) & (votes.sum(axis=1) > 0)
        assert result[n - 1] == pytest.approx(agree.mean())
    has_votes = (pred >= 0).any(axis=0)
    assert result[-1] == pytest.approx(has_votes.mean())


@pytest.mark.parametrize("agree, pi, expected", [
    ([0.5, 0.99, 0.97, 0.99, 1.0], 0.98, 4),        # szczyt po 2 drzewach się nie liczy
    ([0.99, 0.99, 1.0], 0.98, 1),
    ([0.99, 0.99, 1.0], 1.0, 3),
])
def test_n_trees_for_agreement(agree, pi, expected):
    assert n_trees_for_agreement(np.array(agree), pi) == expected


def test_margin_pi_val_meets_pi_on_calibration_and_predicts_with_ranked_trees(five):
    m = MarginPi(pi=0.95, calib="val").fit(five.rf, five.X_train, five.y_train,
                                          five.X_val, five.y_val)
    assert m.name == "MARGINPI_pi95_val" and m.pi == 0.95
    # na zbiorze walidacyjnym głosują wszystkie drzewa: krzywa to zgodność wprost
    full = full_vote(five.rf, five.X_val)
    for n in (m.n_star, T):
        agree = (full_vote(five.rf, five.X_val, m.ranking_order[:n]) == full).mean()
        assert agree == pytest.approx(m.agreement[n - 1]) and agree >= 0.95
    assert (m.agreement[m.n_star - 1:] >= 0.95).all()
    if m.n_star > 1:
        assert m.agreement[m.n_star - 2] < 0.95
    y, n = check_batch_equals_online(m, five.X_test)
    assert (n == m.n_star).all()
    np.testing.assert_array_equal(y, full_vote(five.rf, five.X_test, m.ranking_order[: m.n_star]))


def test_margin_pi_n_star_monotone_in_pi_and_built_from_config(three):
    m = build_method({"type": "margin_pi", "pi": 0.9, "ranking": "none"})
    assert isinstance(m, MarginPi) and m.name == "MARGINPI_pi90_norank"
    m.fit(three.rf, three.X_train, three.y_train)
    np.testing.assert_array_equal(m.ranking_order, np.arange(T))
    n_stars = [m.set_pi(pi).n_star for pi in (0.5, 0.8, 0.9, 0.95, 0.99, 1.0)]
    assert n_stars == sorted(n_stars) and 1 <= n_stars[0] and n_stars[-1] <= T
    assert m.name == "MARGINPI_pi90_norank"         # set_pi nie zmienia nazwy
    with pytest.raises(ValueError, match="pi"):
        MarginPi(pi=0.0)


# MarginWorstCase (wariant własny): N* z pesymistycznego marginesu

@pytest.mark.parametrize("votes, T, expected", [
    ([7, 3, 1], 11, 8),         # L = 4: usunięcie 3 głosów lidera zostawia przewagę 1
    ([5, 5, 1], 11, 11),        # remis: cały las
    ([11, 0], 11, 1),           # jednomyślnie: jedno drzewo
    ([4, 0], 20, 5),            # OOB: 4 z 20 drzew, ułamek (4 - 4 + 1) / 4 przeskalowany na T
])
def test_trees_needed_cases(votes, T, expected):
    assert trees_needed(np.array([votes]), T)[0] == expected


@pytest.mark.parametrize("l", [2, 3, 5])
def test_trees_needed_is_worst_case_subset_size(l):
    """Bez braków głosów (m = T): decyzja przetrwa usunięcie T - n_x drzew lidera, a usunięcie
    o jedno więcej już nie (o ile lider ma ścisłą przewagę)."""
    T_ = 15
    rng = np.random.default_rng(20 + l)
    votes = votes_from_predictions(rng.integers(0, l, size=(T_, 300)), l)
    need = trees_needed(votes, T_)
    for v, n in zip(votes, need):
        leader, lead = v.argmax(), np.sort(v)[-1] - np.sort(v)[-2]
        removed = v.copy()
        removed[leader] -= T_ - n                   # najgorszy przypadek: wszystkie od lidera
        if lead > 0:
            assert removed[leader] > np.delete(removed, leader).max()
            if n > 1:
                removed[leader] -= 1
                assert removed[leader] <= np.delete(removed, leader).max()
        else:
            assert n == T_


@pytest.mark.parametrize("pi", [0.5, 0.9, 0.98, 1.0])
def test_n_trees_for_quantile(pi):
    need = np.random.default_rng(1).integers(1, 52, 100)
    n = n_trees_for_quantile(need, pi)
    assert (need <= n).mean() >= pi - 1e-12
    assert (need <= n - 1).mean() < pi
    assert n_trees_for_quantile(np.arange(1, 101), 0.98) == 98    # bez błędu 0.98 * 100


def test_margin_wc_quantile_val_is_at_least_margin_pi_and_meets_pi(five):
    fit = dict(X_train=five.X_train, y_train=five.y_train, X_val=five.X_val, y_val=five.y_val)
    wc = MarginWorstCase(pi=0.9, calib="val").fit(five.rf, **fit)
    mp = MarginPi(pi=0.9, calib="val").fit(five.rf, **fit)
    assert wc.name == "MARGINWC_pi90_val" and wc.pi == 0.9
    np.testing.assert_array_equal(wc.ranking_order, mp.ranking_order)
    full = full_vote(five.rf, five.X_val)
    for pi in (0.5, 0.8, 0.9, 0.95, 0.99):
        # gwarancja dla dowolnego podzbioru, więc i dla prefiksu rankingu: MARGINPI nie później
        assert wc.set_pi(pi).n_star >= mp.set_pi(pi).n_star
        for n in (wc.n_star, (wc.n_star + T) // 2, T):
            assert (full_vote(five.rf, five.X_val, wc.ranking_order[:n]) == full).mean() >= pi
    y, n = check_batch_equals_online(wc, five.X_test)
    assert (n == wc.n_star).all()
    np.testing.assert_array_equal(y, full_vote(five.rf, five.X_test, wc.ranking_order[: wc.n_star]))


def test_margin_wc_normal_rule_and_parameter_checks(three):
    m = build_method({"type": "margin_wc", "rule": "normal", "k": 2.0})
    assert isinstance(m, MarginWorstCase) and m.name == "MARGINWC_k2_norm" and m.pi is None
    m.fit(three.rf, three.X_train, three.y_train)
    pred, y = calibration_predictions(three.rf, three.X_train, three.y_train, m.n_calib)
    mu, sigma = margin_stats(votes_from_predictions(pred, 3), y)
    assert (m.mu, m.sigma) == (mu, sigma)
    assert m.n_star == int(np.clip(np.ceil(T * (1 - mu + 2.0 * sigma)), 1, T))
    n_stars = [m.set_k(k).n_star for k in (-3, -1, 0, 1, 3)]
    assert n_stars == sorted(n_stars) and m.name == "MARGINWC_k2_norm"
    assert MarginWorstCase().name == "MARGINWC_pi98"
    with pytest.raises(ValueError, match="rule='normal'"):
        MarginWorstCase(k=1.0)
    with pytest.raises(ValueError, match="rule='quantile'"):
        MarginWorstCase(rule="normal", pi=0.98)
    with pytest.raises(ValueError, match="set_pi"):
        m.set_pi(0.9)
    with pytest.raises(ValueError, match="rule"):
        MarginWorstCase(rule="median")


# ---------------------------------------------------------------------------------------
# Metoda własna (own.py, klasyfikacja)
# ---------------------------------------------------------------------------------------

def fit_all(method, case):
    return method.fit(case.rf, case.X_train, case.y_train, case.X_val, case.y_val)


@pytest.mark.parametrize("multiclass", ["full", "pair"])
def test_own_lam_one_is_hyper(three, multiclass):
    own = fit_all(Own(pi=0.95, lam=1.0, multiclass=multiclass), three)
    hyper = fit_all(Hyper(pi=0.95, multiclass=multiclass), three)
    np.testing.assert_array_equal(own.threshold, hyper.threshold)


def test_own_lam_zero_is_ib_pruning(binary):
    a = fit_all(Own(pi=0.95, lam=0.0), binary).predict_batch(binary.X_test)
    b = IBPruning(pi=0.95).fit(binary.rf).predict_batch(binary.X_test)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


@pytest.mark.parametrize("case, multiclass", [("three", "full"), ("five", "pair")])
def test_own_glee_variant_stops_at_first_of_both_rules(request, case, multiclass):
    """CHANGELOG.md: z glee = true liczba drzew to minimum z HYPER-a (own bez glee) i GLEE."""
    c = request.getfixturevalue(case)
    plain = fit_all(Own(pi=0.95, lam=0.5, multiclass=multiclass), c)
    merged = fit_all(Own(pi=0.95, lam=0.5, glee=True, pi_glee=0.9, min_votes=8,
                         multiclass=multiclass), c)
    glee = Glee(pi=0.9, min_votes=8, order="fixed").fit(c.rf)
    _, n_plain = plain.predict_batch(c.X_test)
    _, n_glee = glee.predict_batch(c.X_test)
    _, n = check_batch_equals_online(merged, c.X_test)
    np.testing.assert_array_equal(n, np.minimum(n_plain, n_glee))


# ---------------------------------------------------------------------------------------
# forest_memo: wyniki pośrednie wspólne dla metod jednego lasu
# ---------------------------------------------------------------------------------------

def test_forest_memo_computes_once_per_forest_and_key(binary):
    rf = RandomForestClassifier(n_estimators=5, random_state=0).fit(binary.X_train,
                                                                     binary.y_train)
    calls = []

    def compute():
        calls.append(1)
        return np.arange(3), [np.ones(2)]

    first = forest_memo(rf, ("k", 1), compute)
    assert forest_memo(rf, ("k", 1), compute) is first and len(calls) == 1
    # tylko do odczytu, także w zagnieżdżonych listach i krotkach
    assert not first[0].flags.writeable and not first[1][0].flags.writeable
    forest_memo(rf, ("k", 2), compute)                      # inny klucz
    forest_memo(binary.rf, ("k", 1), compute)               # inny las
    assert len(calls) == 3
    rf.fit(binary.X_train, binary.y_train)                  # ponowne uczenie: nowe estimators_
    forest_memo(rf, ("k", 1), compute)
    assert len(calls) == 4


def test_array_key_depends_on_content_shape_and_dtype():
    a = np.arange(6, dtype=np.int64)
    assert array_key(a) == array_key(a.copy())
    assert array_key(a) != array_key(a.reshape(2, 3))
    assert array_key(a) != array_key(a.astype(np.int32))
    b = a.copy()
    b[0] = 9
    assert array_key(a) != array_key(b)


def test_calibration_shares_oob_and_val_predictions(three):
    rows = sample_rows(three.rf, three.X_train, 200)
    first = oob_predictions(three.rf, three.X_train, rows)
    assert oob_predictions(three.rf, three.X_train, rows) is first
    assert oob_predictions(three.rf, three.X_train, rows[:-1]) is not first   # inne wiersze
    # zbiór walidacyjny: val_votes = głosowanie wprost, val_predictions z tej samej macierzy
    votes = val_votes(three.rf, three.X_val)
    expected = np.stack([(tree_index_predictions(three.rf, three.X_val) == c).sum(axis=0)
                         for c in range(len(three.rf.classes_))], axis=1)
    np.testing.assert_array_equal(votes, expected)
    pred, y = val_predictions(three.rf, three.X_val, three.y_val)
    np.testing.assert_array_equal(votes_from_predictions(pred, len(three.rf.classes_)), votes)
    assert val_predictions(three.rf, three.X_val, three.y_val)[0] is pred


def test_methods_share_calibration_results_of_one_forest(three):
    # OWN z regułą GLEE i bez: to samo a priori, więc ta sama tablica progów HYPER
    own, own_glee = (Own(pi=0.95, lam=0.5, glee=g).fit(three.rf, three.X_train, three.y_train)
                     for g in (False, True))
    assert own_glee.threshold is own.threshold
    np.testing.assert_array_equal(own.threshold, hyper_table(own.prior, own.pi))
    # MARGIN i MARGINPI na tym samym zbiorze kalibracyjnym: jeden ranking drzew
    margin = MarginEarlyStop(k=0.0).fit(three.rf, three.X_train, three.y_train)
    margin_pi = MarginPi(pi=0.95).fit(three.rf, three.X_train, three.y_train)
    assert margin_pi.ranking_order is margin.ranking_order
    margin_val = MarginEarlyStop(k=0.0, calib="val").fit(three.rf, three.X_train, three.y_train,
                                                         three.X_val, three.y_val)
    assert margin_val.ranking_order is not margin.ranking_order
    # wspólne wyniki są tylko do odczytu: metoda nie może ich zmienić innym metodom
    with pytest.raises(ValueError, match="read-only"):
        own.threshold[0] = 0


# ---------------------------------------------------------------------------------------
# multiclass = k: lider i k - 1 najsilniejszych rywali (base.py, ib_pruning.py, hyper.py)
# ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [0, 1, True, "three", 2.0, "Pair"])
def test_multiclass_rejects_bad_values(bad):
    with pytest.raises(ValueError, match="multiclass"):
        check_multiclass("X", bad)
    with pytest.raises(ValueError, match="multiclass"):
        IBPruning(pi=0.95, multiclass=bad)


def test_multiclass_names_use_fixed_k():
    assert IBPruning(pi=0.95, multiclass="pair").name == "IB_pi95_top2"
    assert IBPruning(pi=0.95, multiclass=2).name == "IB_pi95_top2"
    assert Hyper(pi=0.95, multiclass=3, order="random").name == "HYPER_pi95_top3_rand"
    assert Hyper(pi=0.95, multiclass=3, rivals="identified").name == "HYPER_pi95_top3_id"
    assert Own(pi=0.95, multiclass=4, calib="val").name == "OWN_lam0.5_pi95_top4_val"
    with pytest.raises(ValueError, match="rivals"):
        Hyper(pi=0.95, rivals="identified")         # "full" już rozróżnia wszystkie klasy
    with pytest.raises(ValueError, match="rivals"):
        Hyper(pi=0.95, multiclass=2, rivals="named")


def test_stop_top_reads_leader_and_strongest_rivals():
    ib3, _, _, _ = load_table("T51_L3_pi95.npz")
    votes = all_vote_states(T, 4, s_max=24)
    expected = [stop_ib_one(np.sort(v)[-3:], ib3) for v in votes]
    np.testing.assert_array_equal(stop_top(votes, ib3, 3), expected)
    assert [stop_top_one(v, ib3, 3) for v in votes[::37]] == expected[::37]
    # k = l: to samo co pełna reguła IB, k = 2: dawna reguła pary
    votes3 = all_vote_states(T, 3)
    np.testing.assert_array_equal(stop_top(votes3, ib3, 3), stop_ib(votes3, ib3))
    ib2, _, _, _ = load_table("T51_L2_pi95.npz")
    t = np.sort(votes, axis=1)
    np.testing.assert_array_equal(stop_top(votes, ib2, 2), t[:, -1] >= ib2[t[:, -2]])


def test_ib_top_k_equals_full_when_k_is_l_and_stops_early_on_five(three, five):
    full = IBPruning(pi=0.95).fit(three.rf).predict_batch(three.X_test)
    top3 = IBPruning(pi=0.95, multiclass=3).fit(three.rf).predict_batch(three.X_test)
    np.testing.assert_array_equal(full[0], top3[0])
    np.testing.assert_array_equal(full[1], top3[1])
    m = IBPruning(pi=0.95, multiclass=3).fit(five.rf)
    assert m.threshold.shape == table_shape(T, 3)
    _, n = check_batch_equals_online(m, five.X_test)
    _, n2 = IBPruning(pi=0.95, multiclass=2).fit(five.rf).predict_batch(five.X_test)
    assert n.mean() < T and (n >= n2).mean() > 0.9  # więcej rywali: ostrożniej niż para
    with pytest.raises(FileNotFoundError, match="smaller multiclass"):
        IBPruning(pi=0.95, multiclass=4).fit(five.rf)


def test_topk_prior_by_hand_and_symmetric_in_rivals():
    prior = topk_prior(np.array([[10, 2, 0]]), 12, 2, smooth=0)
    assert prior[0, 2] == 1 and prior[1, 10] == 1   # c niejawna: indeks to głosy rywala
    np.testing.assert_allclose(prior[2], 1 / 13)    # klasa bez próbek: jednostajny
    votes = np.random.default_rng(4).integers(0, 9, size=(400, 5))
    prior = topk_prior(votes, 20, 3)
    np.testing.assert_allclose(prior, prior.transpose(0, 2, 1), atol=1e-15)
    np.testing.assert_allclose(prior.sum(axis=(1, 2)), 1)
    assert (prior[:, np.indices((21, 21)).sum(axis=0) > 20] == 0).all()


def test_topk_table_matches_brute_force_three_classes():
    T_, pi = 12, 0.9
    rng = np.random.default_rng(6)
    p = rng.random((3, T_ + 1, T_ + 1))
    p[rng.random(p.shape) < 0.5] = 0
    prior = p + p.transpose(0, 2, 1)                # rywale anonimowi: a priori symetryczne
    prior[:, np.indices((T_ + 1, T_ + 1)).sum(axis=0) > T_] = 0
    prior /= prior.sum(axis=(1, 2), keepdims=True)
    votes = all_vote_states(T_, 3)
    stop = stop_hyper_top(votes, topk_table(prior, pi), 3)
    for v, s in zip(votes, stop):
        c = int(v.argmax())
        if (v == v[c]).sum() > 1:                   # remis: lider niewyznaczony, bez stopu
            assert not s
        else:                                       # urna rywale + c (ostatnia)
            assert s == hyper_brute_force_stop(np.r_[np.delete(v, c), v[c]], prior[c], pi)


def test_hyper_identified_equals_full_when_k_is_l(three):
    full = fit_all(Hyper(pi=0.95), three)
    ident = fit_all(Hyper(pi=0.95, multiclass=3, rivals="identified"), three)
    np.testing.assert_array_equal(ident.subsets, [[0, 1, 2]])
    np.testing.assert_array_equal(ident.threshold[0], full.threshold)
    for a, b in zip(check_batch_equals_online(ident, three.X_test),
                    full.predict_batch(three.X_test)):
        np.testing.assert_array_equal(a, b)


def test_hyper_identified_unseen_subset_is_ib():
    ib3, pi, _, _ = load_table("T51_L3_pi95.npz")
    table = subset_tables(np.zeros((0, T + 1, T + 1)), pi, T, 3)
    votes = all_vote_states(T, 5, s_max=14)
    np.testing.assert_array_equal(
        stop_hyper_subsets(votes, table, np.zeros(0, dtype=np.int64), 3), stop_top(votes, ib3, 3))


def test_subset_priors_keys_are_sorted_and_skip_chance_members():
    votes = np.array([[5, 0, 3, 1], [0, 4, 4, 2], [6, 0, 0, 0], [1, 2, 0, 3]])
    subsets, priors = subset_priors(votes, 10, 3, smooth=0)
    np.testing.assert_array_equal(subsets, [[0, 1, 3], [0, 2, 3], [1, 2, 3]])  # bez [6,0,0,0]
    keys = subset_keys(subsets, 4)
    assert (np.diff(keys) > 0).all()
    np.testing.assert_allclose(priors.sum(axis=(1, 2)), 1)


@pytest.mark.parametrize("rivals", ["anonymous", "identified"])
def test_hyper_top3_on_five_classes(five, rivals):
    m = fit_all(Hyper(pi=0.95, multiclass=3, rivals=rivals), five)
    y, n = check_batch_equals_online(m, five.X_test)
    assert n.mean() < T
    full = full_vote(five.rf, five.X_test)
    np.testing.assert_array_equal(y[n == T], full[n == T])
    own = fit_all(Own(pi=0.95, lam=1.0, multiclass=3, rivals=rivals), five)
    np.testing.assert_array_equal(own.threshold, m.threshold)
    # lam = 0: a priori jednostajne, czyli reguła IB dla k = 3 klas
    a = fit_all(Own(pi=0.95, lam=0.0, multiclass=3, rivals=rivals), five).predict_batch(
        five.X_test)
    b = IBPruning(pi=0.95, multiclass=3).fit(five.rf).predict_batch(five.X_test)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_hyper_top_k_too_many_states_rejected(five):
    assert (T + 1) ** 4 > MAX_CELLS
    with pytest.raises(ValueError, match="smaller multiclass"):
        Hyper(pi=0.95, multiclass=5).fit(five.rf, five.X_train)
