"""Metody regresyjne: IBREG, GLEEREG, OWNREG (docs/Testy.md).

Odniesienie: wzory z docs/metody/Metody regresyjne.md zapisane wprost: stop po t drzewach,
gdy c[t] * sigma_t <= delta, gdzie
    ib_reg:   c[t] = t_{t-1,(1+pi)/2} * sqrt((T - t) / (T t)),           sigma_t = s_t
    glee_reg: c[t] = z_{(1+pi)/2} * rho_t / sqrt(t),                       sigma_t = s_t
    own_reg:  c[t] = t_{nu0+t-1,(1+pi)/2} * sqrt((T - t) / (T t)),
              sigma_t = sqrt((nu0 sigma0^2 + (t - 1) s_t^2) / (nu0 + t - 1)),
s_t to odchylenie standardowe (ddof = 1) pierwszych t wyjść drzew sklearn, liczone przez numpy
(biblioteka: suma kwadratów w pętli i próg przekształcony do S_t <= threshold_S[t])."""
import numpy as np
import pytest
from scipy.stats import chi2, norm
from scipy.stats import t as student

from quick_inference import GleeRegression, IBRegression, OwnRegression
from quick_inference.own_regression import fit_variance_prior

from conftest import T, binomial_slack, oob_mask, reg_tree_outputs

DELTA = 8.0         # ok. 0.1 odchylenia y_train i 1/3 typowego rozrzutu wyjść drzew


def ib_c(t, pi):
    return student.ppf((1 + pi) / 2, t - 1) * np.sqrt((T - t) / (T * t))


def glee_c(t, pi):
    rho = np.sqrt((T - t) / (T - 1)) if t > 0.05 * T else 1.0
    return norm.ppf((1 + pi) / 2) * rho / np.sqrt(t)


def check_rule(outputs, y, n_used, c, sigma, t_min, delta):
    """Dla każdej próbki: predykcja = średnia pierwszych n_used wyjść; warunek spełniony
    w chwili stopu (n_used < T) i niespełniony dla każdego dozwolonego t < n_used."""
    for i in range(outputs.shape[1]):
        o, t = outputs[:, i], int(n_used[i])
        assert y[i] == pytest.approx(o[:t].mean(), rel=1e-9, abs=1e-9), i
        if t < T:
            assert t >= t_min, i
            assert c(t) * sigma(o[:t]) <= delta * (1 + 1e-9), i
        for tt in range(max(t_min, 2), t):
            assert c(tt) * sigma(o[:tt]) > delta * (1 - 1e-9), (i, tt)


@pytest.mark.parametrize("kind", ["ib", "glee"])
def test_rule_by_definition(regression, kind):
    pi, t_min = 0.9, 3
    if kind == "ib":
        method, c = IBRegression(pi=pi, delta=DELTA, t_min=t_min, calibrate="none"), ib_c
    else:
        method, c = GleeRegression(pi=pi, delta=DELTA, t_min=t_min, calibrate="none"), glee_c
    y, n_used = method.fit(regression.rf).predict_batch(regression.X_test)
    check_rule(reg_tree_outputs(regression.rf, regression.X_test), y, n_used,
               lambda t: c(t, pi), lambda o: o.std(ddof=1), t_min, DELTA)
    assert n_used.mean() < 0.9 * T


def test_own_reg_prior_and_rule(regression):
    """nu0 podane liczbą: sigma0^2 = mediana wariancji (ddof = 1) wyjść drzew out-of-bag
    próbek uczących z co najmniej dwoma takimi drzewami (rf.estimators_samples_); reguła
    stopu ze wzoru z a priori."""
    rf, nu0, pi = regression.rf, 4.0, 0.9
    outputs = reg_tree_outputs(rf, regression.X_train)
    mask = oob_mask(rf, len(regression.X_train))
    variances = [outputs[mask[:, i], i].var(ddof=1) for i in range(mask.shape[1])
                 if mask[:, i].sum() >= 2]
    sigma0_2 = float(np.median(variances))
    method = OwnRegression(pi=pi, delta=DELTA, nu0=nu0, calibrate="none").fit(
        rf, regression.X_train)
    assert method.sigma0_2 == pytest.approx(sigma0_2, rel=1e-9)

    def c(t):
        return student.ppf((1 + pi) / 2, nu0 + t - 1) * np.sqrt((T - t) / (T * t))

    def sigma(o):
        t = len(o)
        return np.sqrt((nu0 * sigma0_2 + (t - 1) * o.var(ddof=1)) / (nu0 + t - 1))

    y, n_used = method.predict_batch(regression.X_test)
    check_rule(reg_tree_outputs(rf, regression.X_test), y, n_used, c, sigma, 2, DELTA)
    assert n_used.mean() < 0.9 * T


def test_fit_variance_prior_recovers_truth():
    """Dane z modelu, który zakłada metoda: sigma_i^2 ~ skalowany odwrotny chi^2(nu0 = 8,
    sigma0^2 = 2), s_i^2 = sigma_i^2 chi^2(k_i) / k_i. Estymator ma odzyskać (8, 2)."""
    rng = np.random.default_rng(8)
    n, nu0, sigma0_2 = 5000, 8.0, 2.0
    dof = rng.integers(5, 25, size=n).astype(float)
    sigma2 = nu0 * sigma0_2 / chi2.rvs(nu0, size=n, random_state=rng)
    s2 = sigma2 * chi2.rvs(dof, random_state=rng) / dof
    nu0_hat, sigma0_2_hat = fit_variance_prior(s2, dof)
    assert nu0_hat == pytest.approx(nu0, rel=0.15)
    assert sigma0_2_hat == pytest.approx(sigma0_2, rel=0.15)


@pytest.mark.parametrize("make", [
    lambda: IBRegression(pi=0.9, delta_std=0.1),
    lambda: GleeRegression(pi=0.9, delta_std=0.1),
    lambda: OwnRegression(pi=0.9, delta_std=0.1),
    lambda: IBRegression(pi=0.9, delta_std=0.1, calibrate="normal"),
], ids=["ib_reg", "glee_reg", "own_reg", "ib_reg_normal"])
def test_calibrated_guarantee(regression, make):
    """Z kalibracją: odsetek próbek testowych z |y - rf.predict| > delta <= 1 - pi (z marginesem
    3 sigma), przy wyraźnie wcześniejszym stopie."""
    method = make().fit(regression.rf, regression.X_train, regression.y_train)
    y, n_used = method.predict_batch(regression.X_test)
    errors = np.abs(y - regression.rf.predict(regression.X_test)) > method.delta
    assert errors.mean() <= 0.1 + binomial_slack(0.9, len(y))
    assert method.pi_adj >= method.pi
    assert n_used.mean() < 0.6 * T


def simulated_stop_error(p: float, t_min: int, scale: float, Z: np.ndarray, delta: float) -> float:
    """Własna symulacja (inny seed i liczba ścieżek niż w bibliotece): wyjścia drzew
    ~ N(0, scale^2), reguła ib_reg na poziomie p, odsetek ścieżek, których średnia w chwili
    stopu różni się od średniej wszystkich T wyjść o więcej niż delta."""
    t = np.arange(1, T + 1)
    c = np.full(T, np.inf)
    ok = t >= max(t_min, 2)
    c[ok] = student.ppf((1 + p) / 2, t[ok] - 1) * np.sqrt((T - t[ok]) / (T * t[ok]))
    Y = Z * scale
    total = np.cumsum(Y, axis=1)
    mean = total / t
    s = np.sqrt(np.maximum(np.cumsum(Y * Y, axis=1) - total ** 2 / t, 0) / np.maximum(t - 1, 1))
    stop = np.zeros(Y.shape, dtype=bool)
    stop[:, ok] = c[ok] * s[:, ok] <= delta         # t < t_min: nie wolno przerwać
    stop[:, -1] = True
    k = stop.argmax(axis=1)
    return float(np.mean(np.abs(mean[np.arange(len(Y)), k] - mean[:, -1]) > delta))


def test_calibration_needed_and_sufficient(regression):
    """Warunek sprawdzany po każdym drzewie daje w chwili stopu błąd większy niż 1 - pi
    (docs/metody/Metody regresyjne.md), stąd kalibracja pi_adj. Na niezależnie
    wylosowanych ścieżkach normalnych: z poziomem pi błąd przekracza 1 - pi dla którejś skali
    (czyli test odróżnia regułę skalibrowaną od nieskalibrowanej), z poziomem pi_adj
    (calibrate="normal") mieści się w 1 - pi dla każdej skali. Margines: szum obu symulacji
    (20000 ścieżek tu, 10000 w bibliotece)."""
    pi, t_min, delta = 0.95, 2, 1.0
    method = IBRegression(pi=pi, delta=delta, t_min=t_min, calibrate="normal").fit(regression.rf)
    Z = np.random.default_rng(123).standard_normal((20000, T))
    slack = 3 * np.sqrt(pi * (1 - pi) * (1 / 20000 + 1 / 10000))
    scales = (1.0, 2.0, 5.0, 10.0)
    raw = [simulated_stop_error(pi, t_min, sc, Z, delta) for sc in scales]
    calibrated = [simulated_stop_error(method.pi_adj, t_min, sc, Z, delta) for sc in scales]
    assert max(raw) > 1 - pi + slack
    assert max(calibrated) <= 1 - pi + slack


def test_random_order_regression(regression):
    """order="random": po wszystkich drzewach wynik rf.predict; seed daje powtarzalność.
    Mała tolerancja, żeby część próbek naprawdę doszła do T drzew."""
    def run(seed):
        return (IBRegression(pi=0.9, delta=DELTA / 4, order="random", seed=seed,
                             calibrate="none").fit(regression.rf).predict_batch(regression.X_test))
    y, n_used = run(0)
    done = n_used == T
    assert done.any() and not done.all()
    np.testing.assert_allclose(y[done], regression.rf.predict(regression.X_test[done]),
                               rtol=1e-12)
    np.testing.assert_array_equal(run(0)[1], n_used)
    assert np.any(run(1)[1] != n_used)
