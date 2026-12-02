"""Metody regresyjne (methods/regression.py, own_regression.py): warunek stopu = wzory (2), (6),
(10)-(11) dokumentu na wyjściach drzew, konwencje progów, t_min, delta, wariancje out-of-bag,
kalibracja poziomu pi_adj i a priori z empirycznego Bayesa."""
import numpy as np
import pytest
from conftest import T, check_batch_equals_online
from scipy.stats import t as student
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from quick_inference.methods import GleeRegression, IBRegression, OwnRegression, SklearnRFReg
from quick_inference.methods.base import fast_reg_trees
from quick_inference.methods.oob import oob_outputs, oob_variance_stats
from quick_inference.methods.calibration import (CALIB_MIN_OOB, calib_paths, oob_paths, path_stats,
                                                 scale_grid, stop_error_rate, worst_case_on_paths)
from quick_inference.methods.own_regression import fit_variance_prior
from quick_inference.methods.regression import (student_multiplier, sum_sq_threshold,
                                                worst_case_level)


def direct_stop(outputs: np.ndarray, c, delta: float, nu0: float = 0.0,
                sigma0_2: float = 0.0) -> tuple[float, int]:
    """Pierwsze t, dla którego c[t] * sigma_t <= delta; bez stopu: średnia wszystkich drzew."""
    T_ = len(outputs)
    for t in range(1, T_):
        y = outputs[:t]
        dof = nu0 + t - 1
        if not np.isfinite(c[t]) or dof <= 0:
            continue
        sigma = np.sqrt((nu0 * sigma0_2 + ((y - y.mean()) ** 2).sum()) / dof)
        if c[t] * sigma <= delta:
            return y.mean(), t
    return outputs.mean(), T_


def test_sklearn_rf_reg_equals_rf_predict(regression):
    """rf_sklearn w regresji liczy średnią na FastRegTree, a nie przez rf.predict: wynik ten sam."""
    m = SklearnRFReg().fit(regression.rf)
    y, n = check_batch_equals_online(m, regression.X_test)
    np.testing.assert_allclose(y, regression.rf.predict(regression.X_test), rtol=1e-12, atol=0)
    assert (n == T).all()


def test_student_multiplier():
    c = student_multiplier(T, 0.95, t_min=3)
    assert np.isinf(c[:3]).all() and c[T] == 0
    t = 10
    assert c[t] == pytest.approx(student.ppf(0.975, t - 1) * np.sqrt((T - t) / (T * t)))
    assert np.isinf(student_multiplier(T, 0.95, t_min=1)[1])      # brak stopni swobody
    assert np.isfinite(student_multiplier(T, 0.95, t_min=1, nu0=2)[1])


def test_sum_sq_threshold_conventions():
    c = student_multiplier(T, 0.95, t_min=4)
    thr = sum_sq_threshold(c, delta=2.0)
    assert (thr[:4] == -1).all()                    # S_t >= 0 nie spełni warunku
    assert thr[T] == np.inf                         # po wszystkich drzewach zawsze koniec
    assert thr[10] == pytest.approx((2.0 / c[10]) ** 2 * 9)
    thr_prior = sum_sq_threshold(c, 2.0, nu0=5, sigma0_2=100.0)
    assert thr_prior[10] == pytest.approx((2.0 / c[10]) ** 2 * 14 - 500)


@pytest.mark.parametrize("make", [
    lambda: IBRegression(pi=0.9, delta_std=0.1, t_min=6),
    lambda: GleeRegression(pi=0.9, delta_std=0.1, t_min=3),
    lambda: GleeRegression(pi=0.9, delta_std=0.1, t_min=3, fpc=False),   # c[T] > 0
    lambda: OwnRegression(pi=0.9, delta_std=0.1, nu0=5),
    lambda: OwnRegression(pi=0.9, delta_std=0.1),                       # nu0 = "auto"
])
def test_stop_rule_equals_formula(regression, make):
    m = make().fit(regression.rf, regression.X_train, regression.y_train)
    y, n = check_batch_equals_online(m, regression.X_test)
    X = m._X32(regression.X_test)
    out = np.stack([t.predict(X) for t in m.trees], axis=1)
    for i in range(len(out)):
        y_exp, n_exp = direct_stop(out[i], m.multiplier, m.delta, m.nu0, m.sigma0_2)
        assert n[i] == n_exp
        assert y[i] == pytest.approx(y_exp, rel=1e-9, abs=1e-9)
    assert 1 < n.mean() < T                         # przypadek nietrywialny


def test_identical_trees_do_not_stop_before_t_min(regression):
    """docs/kod/methods/regression.md (próg sumy kwadratów): S_t = 0 (identyczne wyjścia) nie może
    zatrzymać próbki
    przed t_min."""
    rf = RandomForestRegressor(n_estimators=20, random_state=0).fit(regression.X_train,
                                                                     regression.y_train)
    rf.estimators_ = [rf.estimators_[0]] * 20       # 20 identycznych drzew: S_t = 0
    X = regression.X_test[:40]
    for m, t_min in ((IBRegression(delta=0.1, t_min=5, calibrate="normal"), 5),
                     (GleeRegression(pi=0.99, delta=0.1, calibrate="normal"), 15)):
        y, n = m.fit(rf).predict_batch(X)
        assert (n == t_min).all(), m.name
        np.testing.assert_allclose(y, rf.predict(X))


def test_delta_std_is_converted_in_fit(regression):
    m = IBRegression(delta_std=0.2, calibrate="normal").fit(regression.rf,
                                                           y_train=regression.y_train)
    assert m.delta == pytest.approx(0.2 * np.std(regression.y_train))
    with pytest.raises(ValueError, match="zero standard deviation"):
        IBRegression(delta_std=0.2, calibrate="normal").fit(regression.rf, y_train=np.ones(10))
    with pytest.raises(ValueError, match="training data"):     # kalibracja "oob" bez X_train
        IBRegression(delta_std=0.2).fit(regression.rf, y_train=regression.y_train)


def test_oob_variances_equal_direct(regression):
    rf = regression.rf
    X = np.asarray(regression.X_train, dtype=np.float32)
    outs = np.stack([t.predict(X) for t in fast_reg_trees(rf)])
    oob = np.stack([np.bincount(s, minlength=len(X)) == 0 for s in rf.estimators_samples_])
    expected = [np.var(outs[oob[:, i], i], ddof=1) for i in range(len(X))
                if oob[:, i].sum() >= 2]
    variances, dof = oob_variance_stats(rf, regression.X_train)
    np.testing.assert_allclose(variances, expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(dof, [k - 1 for k in oob.sum(axis=0) if k >= 2])
    # oob_outputs: wyjścia drzew, które nie widziały próbki, reszta NaN
    out = oob_outputs(rf, regression.X_train)
    np.testing.assert_array_equal(np.isnan(out), ~oob.T)
    np.testing.assert_allclose(out[oob.T], outs.T[oob.T], rtol=1e-6)


def test_path_stats_equal_direct():
    Z = np.random.default_rng(3).normal(size=(5, 9))
    S, D = path_stats(Z)
    for t in range(1, 10):
        y = Z[:, :t]
        np.testing.assert_allclose(S[:, t - 1], ((y - y.mean(1, keepdims=True)) ** 2).sum(1),
                                   rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(D[:, t - 1], np.abs(y.mean(1) - Z.mean(1)), rtol=1e-5,
                                   atol=1e-6)


def test_oob_paths():
    """Ścieżki tylko z próbek z >= CALIB_MIN_OOB wyjściami; po standaryzacji wariancja 1."""
    rng = np.random.default_rng(0)
    out = np.full((4, T), np.nan, dtype=np.float32)
    out[0, :40] = rng.exponential(5.0, 40)          # skośne wyjścia w jednostkach celu
    out[1, :30] = rng.normal(100.0, 2.0, 30)
    out[2, :CALIB_MIN_OOB - 1] = 1.0                # za mało drzew out-of-bag
    out[3, :] = 7.0                                 # stałe wyjścia: pomijane po standaryzacji
    S, D = oob_paths(out, T, standardize=True)
    assert S.shape == D.shape == (len(S), T) and (D[:, -1] == 0).all()
    assert np.median(S[:, -1] / (T - 1)) == pytest.approx(1.0, abs=0.15)
    S_raw, _ = oob_paths(out, T, standardize=False)
    assert S_raw[:, -1].max() > 10 * T              # jednostki celu: wariancja rzędu 25
    with pytest.raises(ValueError, match="out-of-bag"):
        oob_paths(out[2:], T, standardize=True)


def test_oob_paths_do_not_shrink_distance_to_full_mean():
    """Na wyjściach out-of-bag z N(0, 1) rozrzut D_t = |średnia_t - średnia_T| ścieżek
    oob_paths ma być taki jak dla ścieżek normalnych. Dopełnianie ścieżki wyjściami, które
    już są na jej początku, ściągało średnią_T do średniej_t (std D przy t = 0,65 m: ok. 0,8
    prawdziwego), więc kalibracja "oob" zaniżała błąd w chwili stopu."""
    T_ = 301
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((3000, T_)).astype(np.float32)
    out = np.where(rng.random(Z.shape) < 0.368, Z, np.nan).astype(np.float32)   # ok. 110 OOB
    _, D = oob_paths(out, T_, standardize=True)
    _, D_true = calib_paths(T_)
    for t in (10, 40, 70, 100):
        assert D[:, t - 1].std() == pytest.approx(D_true[:, t - 1].std(), rel=0.05), t


def test_scale_grid_covers_observed_delta_over_sigma():
    rng = np.random.default_rng(0)
    sd = np.exp(rng.uniform(np.log(0.5), np.log(4.0), 2000))     # delta / sigma w [0.25, 2]
    out = (rng.normal(size=(2000, T)) * sd[:, None]).astype(np.float32)
    out[:, ::3] = np.nan                            # część drzew widziała próbkę
    grid = scale_grid(out, delta=1.0)
    assert np.all(np.diff(grid) > 0)
    assert 0.2 < grid[0] < 0.3 and 1.7 < grid[-1] < 2.4
    assert len(grid) > 5                            # punkty CALIB_GRID w środku zakresu


def test_fit_variance_prior_recovers_parameters():
    """s_i^2 = sigma_i^2 * chi2_k / k, sigma_i^2 = nu0 * s0^2 / chi2_nu0."""
    rng = np.random.default_rng(0)
    nu0, s02, n = 8.0, 2.0, 20000
    k = rng.integers(20, 200, n).astype(float)
    sigma2 = nu0 * s02 / rng.chisquare(nu0, n)
    s2 = sigma2 * rng.chisquare(k) / k
    nu0_hat, s02_hat = fit_variance_prior(s2, k)
    assert nu0_hat == pytest.approx(nu0, rel=0.1)
    assert s02_hat == pytest.approx(s02, rel=0.05)
    # (prawie) równe wariancje: nu0 rośnie do górnej granicy, s0^2 = wspólna wariancja
    nu0_eq, s02_eq = fit_variance_prior(3.0 * rng.chisquare(k) / k, k)
    assert nu0_eq > 200 and s02_eq == pytest.approx(3.0, rel=0.02)


def test_stop_error_rate_equals_direct():
    """stop_error_rate (przedziały delta) = pętla: pierwszy t z R <= delta, błąd |D_t| > delta."""
    rng = np.random.default_rng(1)
    R = rng.exponential(size=(300, 12)).astype(np.float32)
    R[:, :2] = np.inf                               # przed t_min nie wolno przerwać
    D = rng.exponential(0.5, size=(300, 12)).astype(np.float32)
    D[:, -1] = 0
    deltas = [0.05, 0.3, 0.7, 1.5]
    for delta, rate in zip(deltas, stop_error_rate(R, D, deltas)):
        stop = R <= delta
        stop[:, -1] = True
        k = stop.argmax(axis=1)
        assert rate == pytest.approx(np.mean(D[np.arange(len(D)), k] > delta))


def test_worst_case_level_meets_pi_at_stopping_time():
    """Bez kalibracji błąd w chwili stopu przekracza 1 - pi; z pi_adj nie (na innych ścieżkach)."""
    pi, t_min = 0.95, 2
    p = worst_case_level("student", T, pi, t_min)
    assert pi < p < 1
    S, D = calib_paths(T, seed=7)
    t = np.arange(1, T + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(t > 1, np.sqrt(S / (t - 1)), np.inf)
    grid = np.geomspace(1e-2, 10, 40)

    def worst(level):
        c = student_multiplier(T, level, t_min)[1:]
        with np.errstate(invalid="ignore"):
            R = np.where(np.isfinite(c), c * s, np.inf).astype(np.float32)
        return stop_error_rate(R, D, grid).max()

    assert worst(pi) > 1 - pi
    assert worst(p) <= (1 - pi) + 0.01              # błąd Monte Carlo


def test_worst_case_on_paths_equals_cached_level():
    p = worst_case_on_paths(0.9, lambda q: student_multiplier(T, q, 2), *calib_paths(T))
    assert p == worst_case_level("student", T, 0.9, 2)


def test_calibrate_modes(regression):
    def fit(**kw):
        return IBRegression(pi=0.9, delta_std=0.1, **kw).fit(
            regression.rf, regression.X_train, regression.y_train)
    oob, normal, off = fit(), fit(calibrate="normal"), fit(calibrate=False)
    assert fit(calibrate=True).name == oob.name and fit(calibrate="none").name == off.name
    assert off.name == oob.name + "_nocal" and normal.name == oob.name + "_ncal"
    assert off.pi_adj == 0.9 and normal.pi_adj > 0.9 and oob.pi_adj > 0.9
    assert normal.pi_adj == worst_case_level("student", T, 0.9, 10)    # domyślne t_min
    t_min = normal.t_min
    assert (normal.multiplier[t_min:-1] > off.multiplier[t_min:-1]).all()  # szerszy przedział
    assert normal.predict_batch(regression.X_test)[1].mean() >= \
        off.predict_batch(regression.X_test)[1].mean()
    with pytest.raises(ValueError, match="calibrate"):
        IBRegression(delta_std=0.1, calibrate="val")


def test_ib_regression_deep_trees():
    """Głębokie drzewa często dają identyczne wyjścia (S_2 = 0). Przy t_min = 2 kalibracja daje
    pi_adj = 1 (pełny las) z ostrzeżeniem; domyślne t_min = 10 zostawia wczesny stop."""
    X, y = make_regression(n_samples=600, n_features=6, noise=5, random_state=0)
    X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.3, random_state=0)
    rf = RandomForestRegressor(n_estimators=T, random_state=0).fit(X_train, y_train)
    with pytest.warns(RuntimeWarning, match="pi_adj = 1"):
        stuck = IBRegression(pi=0.95, delta_std=0.1, t_min=2).fit(rf, X_train, y_train)
    assert stuck.pi_adj == 1 and (stuck.predict_batch(X_test)[1] == T).all()
    m = IBRegression(pi=0.95, delta_std=0.1).fit(rf, X_train, y_train)
    assert m.t_min == 10 and m.pi_adj < 1
    assert m.predict_batch(X_test)[1].mean() < 0.8 * T


def test_own_regression_nu0_zero_is_ib(regression):
    own = OwnRegression(pi=0.9, delta_std=0.1, nu0=0).fit(regression.rf, regression.X_train,
                                                            regression.y_train)
    ib = IBRegression(pi=0.9, delta_std=0.1, t_min=own.t_min).fit(
        regression.rf, regression.X_train, regression.y_train)
    assert own.pi_adj == ib.pi_adj
    np.testing.assert_array_equal(own.threshold_S, ib.threshold_S)


@pytest.mark.parametrize("calibrate", ["oob", "normal"])
def test_own_regression_calibration(regression, calibrate):
    m = OwnRegression(pi=0.9, delta_std=0.1, nu0=5, calibrate=calibrate).fit(
        regression.rf, regression.X_train, regression.y_train)
    assert 0.9 <= m.pi_adj <= 1
    check_batch_equals_online(m, regression.X_test)


def test_own_regression_empirical_bayes(regression):
    m = OwnRegression(pi=0.9, delta_std=0.1)
    assert m.name.startswith("OWNREG_nuEB_") and m.t_min == 2
    m.fit(regression.rf, regression.X_train, regression.y_train)
    assert (m.nu0, m.sigma0_2) == fit_variance_prior(m.variances, m.dof)
    assert 0 < m.nu0 and m.sigma0_2 > 0
    with pytest.raises(ValueError, match="nu0"):
        OwnRegression(delta_std=0.1, nu0="eb")


def test_regression_variants_share_calibration(regression, monkeypatch):
    """Warianty różniące się tylko kolejnością drzew liczą kalibrację pi_adj raz na las,
    z tym samym wynikiem co obliczenie wprost; ścieżki out-of-bag są wspólne dla metod."""
    import quick_inference.methods.own_regression as own_module
    import quick_inference.methods.regression as reg_module
    rf = RandomForestRegressor(n_estimators=T, max_depth=5, random_state=11)
    rf.fit(regression.X_train, regression.y_train)
    calls = {"worst": 0, "own": 0, "paths": 0}

    def counted(name, fn):
        def wrapper(*args, **kwargs):
            calls[name] += 1
            return fn(*args, **kwargs)
        return wrapper

    monkeypatch.setattr(reg_module, "worst_case_on_paths",
                        counted("worst", reg_module.worst_case_on_paths))
    monkeypatch.setattr(own_module, "own_level", counted("own", own_module.own_level))
    monkeypatch.setattr(reg_module, "oob_paths", counted("paths", reg_module.oob_paths))
    fit = (rf, regression.X_train, regression.y_train)
    ib = IBRegression(pi=0.98, delta_std=0.05).fit(*fit)
    ib_rand = IBRegression(pi=0.98, delta_std=0.05, order="random", seed=0).fit(*fit)
    assert ib_rand.pi_adj == ib.pi_adj and calls["worst"] == 1
    IBRegression(pi=0.95, delta_std=0.05).fit(*fit)         # inne pi: osobna kalibracja,
    assert calls["worst"] == 2 and calls["paths"] == 1      # te same ścieżki
    own = OwnRegression(pi=0.98, delta_std=0.05).fit(*fit)
    own_rand = OwnRegression(pi=0.98, delta_std=0.05, order="random", seed=0).fit(*fit)
    assert own_rand.pi_adj == own.pi_adj and calls["own"] == 1
    # wynik z pamięci = obliczenie wprost, bez forest_memo
    S, D = oob_paths(ib.outputs, T, standardize=True)
    direct = worst_case_on_paths(0.98, lambda p: student_multiplier(T, p, ib.t_min), S, D,
                                 scale_grid(ib.outputs, ib.delta))
    assert ib.pi_adj == direct
