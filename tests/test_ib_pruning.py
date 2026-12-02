"""IB pruning: tablice progów i reguła stopu (docs/Testy.md).

Odniesienie: model urny Pólyi z artykułu (Hernández-Lobato i in., 2009) przy jednostajnym
a priori. Głosy pozostałych r drzew mają wtedy rozkład Dirichleta-wielomianowy
z parametrami (t_i + 1); dla dwóch klas to rozkład beta-dwumianowy. Biblioteka liczy to samo
rekurencją (win_probability), test - gotowymi rozkładami scipy."""
import re
from itertools import product

import numpy as np
import pytest
from scipy.stats import betabinom, dirichlet_multinomial

from quick_inference import IBPruning, generate_table
from quick_inference.ib_pruning import TABLE_DIR, load_table, p_same, table_path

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


def reference_threshold(rest, T: int, pi: float) -> int:
    """Najmniejsze t_1 >= t_2 (przy sumie <= T), od którego p_win >= pi; T + 1, gdy brak."""
    for t1 in range(rest[0], T - sum(rest) + 1):
        if p_win((t1, *rest), T) >= pi:
            return t1
    return T + 1


def test_p_same_hand():
    """T = 3, głosy (1, 0): przy jednostajnym a priori pozostałe 2 głosy dla klasy 0 mają
    rozkład BetaBin(2, 2, 1): P(X = 0) = B(2, 3) / B(2, 1) = (1/12) / (1/2) = 1/6, a klasa 0
    wygra (co najmniej 2 z 3), gdy X >= 1, więc 5/6. (2, 0): już rozstrzygnięte, 1.
    (1, 1): z symetrii 1/2."""
    assert p_same((1, 0), 3) == pytest.approx(5 / 6, abs=1e-12)
    assert p_same((0, 1), 3) == pytest.approx(5 / 6, abs=1e-12)     # lider to klasa 1
    assert p_same((2, 0), 3) == pytest.approx(1.0, abs=1e-12)
    assert p_same((1, 1), 3) == pytest.approx(0.5, abs=1e-12)


def test_shipped_binary_table():
    table = load_table("T51_L2_pi95.npz")
    assert (table.T, table.l, table.pi) == (51, 2, 0.95)
    expected = [reference_threshold((t2,), 51, 0.95) for t2 in range(51 // 2 + 1)]
    np.testing.assert_array_equal(table.threshold, expected)


# stany (t_2, t_3), t_2 >= t_3, 2 t_2 + t_3 <= 51: małe, średnie i graniczne
L3_STATES = [(0, 0), (1, 0), (1, 1), (2, 1), (3, 0), (3, 3), (4, 4), (5, 5), (6, 3), (7, 0),
             (8, 2), (9, 9), (10, 0), (10, 10), (11, 6), (12, 3), (13, 13), (14, 2), (15, 1),
             (15, 15), (16, 8), (17, 17), (18, 10), (22, 7), (25, 1)]


def test_shipped_three_class_table():
    table = load_table("T51_L3_pi95.npz")
    assert (table.T, table.l, table.pi) == (51, 3, 0.95)
    for rest in L3_STATES:
        assert table.threshold[rest] == reference_threshold(rest, 51, 0.95), rest


def test_generate_table_small(tmp_path, binary):
    path = generate_table(T=11, l=2, pi=0.9, out_dir=tmp_path)
    assert path.parent == tmp_path and path.name == "T11_L2_pi90.npz"
    method = IBPruning(table=path)
    assert method.pi == 0.9
    np.testing.assert_array_equal(load_table(path).threshold,
                                  [reference_threshold((t2,), 11, 0.9) for t2 in range(6)])
    with pytest.raises(ValueError, match="table is for T=11"):
        method.fit(binary.rf)


@pytest.mark.parametrize("path", sorted(TABLE_DIR.glob("*.npz")), ids=lambda p: p.name)
def test_shipped_table_names(path):
    """Nazwa pliku (T{T}_L{l}_pi{pi w %}.npz) jest tym, czego szuka IBPruning(pi=...):
    table_path z parametrów odczytanych z nazwy wskazuje ten sam plik, a plik zawiera te
    parametry (także pi = 0.995 -> "99.5")."""
    T_, l, tag = re.fullmatch(r"T(\d+)_L(\d+)_pi([\d.]+)\.npz", path.name).groups()
    pi = float(tag) / 100
    assert table_path(int(T_), int(l), pi) == path
    table = load_table(path.name)
    assert (table.T, table.l) == (int(T_), int(l))
    assert table.pi == pytest.approx(pi, abs=1e-12)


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


def test_multiclass_equivalences(binary, three):
    """Przy k = l reguła dla lidera i k - 1 rywali to pełna reguła."""
    for case, k in ((binary, 2), (three, 3)):
        full = IBPruning(pi=0.95).fit(case.rf).predict_batch(case.X_test)
        top = IBPruning(pi=0.95, multiclass=k).fit(case.rf).predict_batch(case.X_test)
        np.testing.assert_array_equal(full[0], top[0])
        np.testing.assert_array_equal(full[1], top[1])
