"""Co fit musi dostać i jak reaguje na złe dane (docs/Testy.md). Oczekiwanie: czytelny
ValueError / FileNotFoundError w chwili fit, a nie wyjątek z głębi numpy ani - gorzej - cicha
kalibracja na złych danych."""
import pytest
from sklearn.ensemble import RandomForestClassifier

from quick_inference import (Hyper, IBPruning, IBRegression, MarginEarlyStop, MarginPi,
                             MarginWorstCase, Own, OwnRegression)

OOB_CLASSIFIERS = [lambda: Hyper(pi=0.95), lambda: Own(pi=0.95), lambda: MarginEarlyStop(),
                   lambda: MarginPi(), lambda: MarginWorstCase()]
OOB_REGRESSORS = [lambda: IBRegression(delta=1.0), lambda: OwnRegression(delta=1.0)]


@pytest.mark.parametrize("make", OOB_CLASSIFIERS)
def test_oob_needs_train_data(binary, make):
    with pytest.raises(ValueError, match="training data"):
        make().fit(binary.rf)


@pytest.mark.parametrize("make", [lambda: MarginEarlyStop(), lambda: MarginPi(),
                                  lambda: MarginWorstCase()])
def test_margin_needs_train_labels(binary, make):
    with pytest.raises(ValueError, match="labelled training data"):
        make().fit(binary.rf, binary.X_train)


@pytest.mark.parametrize("make", OOB_REGRESSORS)
def test_regression_oob_needs_train_data(regression, make):
    with pytest.raises(ValueError, match="training data"):
        make().fit(regression.rf)


def test_delta_std_needs_y_train(regression):
    with pytest.raises(ValueError, match="y_train"):
        IBRegression(delta_std=0.1, calibrate="normal").fit(regression.rf)


@pytest.mark.parametrize("make", OOB_CLASSIFIERS)
def test_train_rows_must_match_forest(binary, make):
    """X_test podany zamiast X_train: wiersze nie odpowiadają bootstrapowi lasu, więc
    "out-of-bag" byłoby fikcją."""
    with pytest.raises(ValueError, match="trained on"):
        make().fit(binary.rf, binary.X_test, binary.y_test)


@pytest.mark.parametrize("make", OOB_REGRESSORS)
def test_regression_train_rows_must_match_forest(regression, make):
    with pytest.raises(ValueError, match="trained on"):
        make().fit(regression.rf, regression.X_test, regression.y_test)


def test_no_bootstrap(binary):
    rf = RandomForestClassifier(n_estimators=11, max_depth=3, bootstrap=False, random_state=0)
    rf.fit(binary.X_train, binary.y_train)
    for make in OOB_CLASSIFIERS:
        with pytest.raises(ValueError, match="bootstrap"):
            make().fit(rf, binary.X_train, binary.y_train)


@pytest.mark.parametrize("make", [lambda: Hyper(pi=0.95, calib="val"),
                                  lambda: Own(pi=0.95, calib="val"),
                                  lambda: MarginEarlyStop(calib="val"),
                                  lambda: MarginPi(calib="val")])
def test_val_needs_val_set(binary, make):
    with pytest.raises(ValueError, match="validation set"):
        make().fit(binary.rf, binary.X_train, binary.y_train)


def test_margin_val_needs_labels(binary):
    with pytest.raises(ValueError, match="labelled validation set"):
        MarginPi(calib="val").fit(binary.rf, binary.X_train, binary.y_train, binary.X_val)


@pytest.mark.parametrize("make", [lambda: Hyper(pi=0.95, calib="val"),
                                  lambda: MarginPi(calib="val")])
def test_val_wrong_features(binary, make):
    with pytest.raises(ValueError, match="X_val has shape"):
        make().fit(binary.rf, binary.X_train, binary.y_train, binary.X_val[:, :-1],
                   binary.y_val)


def test_hyper_too_many_states(five):
    """5 klas, T = 51: (T+1)^(l-1) = 52^4 > MAX_CELLS; komunikat wskazuje obejście."""
    with pytest.raises(ValueError, match="too many states.*multiclass"):
        Hyper(pi=0.95).fit(five.rf, five.X_train)


def test_hyper_top2_works_on_five(five):
    """Obejście z komunikatu działa: multiclass=2 nie ma limitu liczby klas."""
    y, _ = Hyper(pi=0.95, multiclass=2).fit(five.rf, five.X_train).predict_batch(five.X_test)
    assert set(y) <= set(five.rf.classes_)


def test_ib_missing_table(five):
    with pytest.raises(FileNotFoundError, match="generate_table"):
        IBPruning(pi=0.95).fit(five.rf)


def test_ib_table_for_other_forest(three):
    """Tablica z pliku ma zapisane T i l; las o innej liczbie klas jest odrzucany."""
    with pytest.raises(ValueError, match="table is for T=51, l=2"):
        IBPruning(table="T51_L2_pi95.npz").fit(three.rf)
