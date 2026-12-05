"""Metody regresyjne: GLEEREG, OWNREG (docs/Testy.md).

Odniesienie: wzory z docs/metody/Metody regresyjne.md zapisane wprost: stop po t drzewach,
gdy c[t] * sigma_t <= delta, gdzie
    glee_reg: c[t] = z_{(1+pi)/2} * rho_t / sqrt(t),                       sigma_t = s_t
    own_reg:  c[t] = t_{nu0+t-1,(1+pi)/2} * sqrt((T - t) / (T t)),
              sigma_t = sqrt((nu0 sigma0^2 + (t - 1) s_t^2) / (nu0 + t - 1)),
              dla nu0 = 0: c[t] = t_{t-1,(1+pi)/2} * sqrt((T - t) / (T t)), sigma_t = s_t,
s_t to odchylenie standardowe (ddof = 1) pierwszych t wyjść drzew sklearn, liczone przez numpy
(biblioteka: suma kwadratów w pętli i próg przekształcony do S_t <= threshold_S[t])."""
import numpy as np
import pytest
from scipy.stats import norm
from scipy.stats import t as student

from quick_inference import GleeRegression, OwnRegression

from conftest import T, binomial_slack, oob_mask, reg_tree_outputs

DELTA = 8.0         # ok. 0.1 odchylenia y_train i 1/3 typowego rozrzutu wyjść drzew


def student_c(t, pi):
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


@pytest.mark.parametrize("kind", ["student", "glee"])
def test_rule_by_definition(regression, kind):
    pi, t_min = 0.9, 3
    if kind == "student":                       # own_reg bez a priori
        method = OwnRegression(pi=pi, delta=DELTA, nu0=0, t_min=t_min, calibrate="none")
        c = student_c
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


def test_calibrated_guarantee(regression):
    """OWNREG bez a priori (nu0 = 0, kalibracja najgorszego przypadku) out-of-bag: odsetek próbek testowych z |y - rf.predict| > delta
    <= 1 - pi (z marginesem 3 sigma), przy wyraźnie wcześniejszym stopie."""
    method = OwnRegression(pi=0.9, delta_std=0.1, nu0=0, t_min=10).fit(
        regression.rf, regression.X_train, regression.y_train)
    y, n_used = method.predict_batch(regression.X_test)
    errors = np.abs(y - regression.rf.predict(regression.X_test)) > method.delta
    assert errors.mean() <= 0.1 + binomial_slack(0.9, len(y))
    assert method.pi_adj >= method.pi
    assert n_used.mean() < 0.6 * T
