"""Drzewa lasu (i członkowie baggingu modeli liniowych i sieci MLP) bez narzutu walidacji
scikit-learn, wspólne dla metod tego samego zespołu (opis: docs/kod/methods/trees.md)."""
from collections.abc import Callable
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import expit
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .types import Features, FloatArray, Forest, IntArray


def to_float32(X: ArrayLike) -> Features:
    return np.ascontiguousarray(X, dtype=np.float32)


class FastTree:
    """Jedno drzewo lasu bez narzutu walidacji tree.predict."""

    __slots__ = ("apply", "leaf_class", "leaf_proba")
    apply: Callable[[Features], IntArray]       # próbki -> indeksy liści
    leaf_class: IntArray                        # indeks liścia -> indeks klasy
    leaf_proba: FloatArray                      # indeks liścia -> rozkład klas (n_węzłów, l)

    def __init__(self, estimator: DecisionTreeClassifier) -> None:
        tree = estimator.tree_
        if tree.value.shape[1] != 1:
            raise ValueError("FastTree supports only single-output trees (n_outputs=1)")
        self.apply = tree.apply
        value = tree.value[:, 0, :]
        self.leaf_class = value.argmax(axis=1)
        # jak DecisionTreeClassifier.predict_proba: wiersz liścia znormalizowany do sumy 1
        self.leaf_proba = np.ascontiguousarray(value / value.sum(axis=1, keepdims=True))

    def predict(self, X: Features) -> IntArray:
        return self.leaf_class[self.apply(X)]

    def predict_proba(self, X: Features) -> FloatArray:
        """Prawdopodobieństwa klas drzewa (soft voting), kształt (n, l)."""
        return self.leaf_proba[self.apply(X)]


class FastRegTree:
    """Jedno drzewo lasu regresyjnego: jak FastTree, ale liść daje wartość, a nie klasę."""

    __slots__ = ("apply", "leaf_value")
    apply: Callable[[Features], IntArray]       # próbki -> indeksy liści
    leaf_value: FloatArray                      # indeks liścia -> wyjście drzewa

    def __init__(self, estimator: DecisionTreeRegressor) -> None:
        tree = estimator.tree_
        if tree.value.shape[1] != 1:
            raise ValueError("FastRegTree supports only single-output trees (n_outputs=1)")
        self.apply = tree.apply
        self.leaf_value = np.ascontiguousarray(tree.value[:, 0, 0])

    def predict(self, X: Features) -> FloatArray:
        return self.leaf_value[self.apply(X)]


# aktywacje warstw ukrytych MLPClassifier (parametr activation); logistic przez expit, bo
# np.exp przy dużym |z| daje RuntimeWarning (przepełnienie)
ACTIVATIONS: dict[str, Callable[[FloatArray], FloatArray]] = {
    "relu": lambda z: np.maximum(z, 0),
    "tanh": np.tanh,
    "logistic": expit,
    "identity": lambda z: z,
}


class FastNet:
    """Członek baggingu (BaggingClassifier) bez narzutu walidacji predict: model liniowy
    (LogisticRegression, LinearSVC: sieć bez warstw ukrytych) albo MLPClassifier, sam albo
    w Pipeline ze StandardScaler na początku. Daje tylko predict (indeks klasy zespołu), więc
    nadaje się wyłącznie do hard votingu.

    Skaler wchodzi w pierwszą warstwę: w·(x - mu)/s + b = (w/s)·x + (b - (w/s)·mu). Pierwsza
    warstwa jest rozwinięta na wszystkie cechy zespołu (zera dla cech, których członek nie
    widział: BaggingClassifier z max_features < 1), więc predict bierze pełne X, jak FastTree.
    BaggingClassifier uczy członków na y zakodowanym 0..l-1, więc classes_ członka to od razu
    indeksy klas zespołu; członek, którego bootstrap nie trafił jakiejś klasy, ma ich mniej.
    Obliczenia w float64: w float32 punkty przy granicy decyzji dawałyby inne klasy niż
    estimator.predict."""

    __slots__ = ("weights", "biases", "activation", "classes")
    weights: list[FloatArray]                   # warstwa k: (wejścia, wyjścia)
    biases: list[FloatArray]
    activation: Callable[[FloatArray], FloatArray]  # między warstwami (MLP)
    classes: IntArray                           # wyjście członka -> indeks klasy zespołu

    def __init__(self, estimator: Any, features: ArrayLike, n_features: int) -> None:
        scaler, estimator = _scaler_and_model(estimator)
        if hasattr(estimator, "coefs_"):        # MLPClassifier
            weights = [np.asarray(w, dtype=float) for w in estimator.coefs_]
            biases = [np.asarray(b, dtype=float) for b in estimator.intercepts_]
            if estimator.activation not in ACTIVATIONS:
                raise ValueError(f"FastNet: unsupported activation {estimator.activation!r}")
            self.activation = ACTIVATIONS[estimator.activation]
        elif hasattr(estimator, "coef_"):       # model liniowy
            weights = [np.atleast_2d(np.asarray(estimator.coef_, dtype=float)).T]
            biases = [np.asarray(estimator.intercept_, dtype=float).reshape(-1)]
            self.activation = ACTIVATIONS["identity"]
        else:
            raise ValueError(f"FastNet supports linear models (coef_) and MLPClassifier "
                             f"(coefs_), got {type(estimator).__name__}")
        W0, b0 = weights[0], biases[0]
        if scaler is not None:
            mean, scale = scaler
            W0 = W0 / scale[:, None]
            b0 = b0 - mean @ W0
        features = np.asarray(features)
        if W0.shape[0] != len(features):
            raise ValueError(f"FastNet: the member has {W0.shape[0]} inputs, "
                             f"but {len(features)} feature indices")
        full = np.zeros((n_features, W0.shape[1]))
        for j, f in enumerate(features):        # pętla: bootstrap_features może powtórzyć cechę
            full[f] += W0[j]
        self.weights = [full, *weights[1:]]
        self.biases = [b0, *biases[1:]]
        self.classes = np.asarray(estimator.classes_, dtype=np.intp)

    def predict(self, X: Features) -> IntArray:
        z = X @ self.weights[0] + self.biases[0]
        for W, b in zip(self.weights[1:], self.biases[1:]):
            z = self.activation(z) @ W + b
        if z.shape[1] == 1:     # dwie klasy: logistic(z) > 0.5 albo decision_function > 0
            return self.classes[(z[:, 0] > 0).astype(np.intp)]
        return self.classes[z.argmax(axis=1)]     # softmax monotoniczny: argmax wyjść


def _scaler_and_model(estimator: Any) -> tuple[tuple[FloatArray, FloatArray] | None, Any]:
    """((mu, s) skalera albo None, model): Pipeline ze StandardScaler i modelem albo sam
    model."""
    if not isinstance(estimator, Pipeline):
        return None, estimator
    steps = [step for _, step in estimator.steps
             if step is not None and not isinstance(step, str)]     # bez "passthrough"
    if len(steps) == 1:
        return None, steps[0]
    if len(steps) != 2 or not isinstance(steps[0], StandardScaler):
        raise ValueError("FastNet supports a Pipeline of StandardScaler and a model only")
    scaler = steps[0]
    n = scaler.n_features_in_
    mean = scaler.mean_ if scaler.with_mean else np.zeros(n)
    scale = scaler.scale_ if scaler.with_std else np.ones(n)
    return (np.asarray(mean, dtype=float), np.asarray(scale, dtype=float)), steps[1]


_FAST_TREES: WeakKeyDictionary[Forest, tuple[list[Any], list[Any]]] = WeakKeyDictionary()


def _cached(rf: Forest, build: Callable[[], list[Any]]) -> list[Any]:
    cached = _FAST_TREES.get(rf)
    if cached is None or cached[0] is not rf.estimators_:   # nowy las albo uczony ponownie
        cached = (rf.estimators_, build())
        _FAST_TREES[rf] = cached
    return cached[1]


def fast_trees(rf: RandomForestClassifier | BaggingClassifier) -> list[Any]:
    """Członkowie zespołu klasyfikacyjnego w kolejności rf.estimators_, wspólni dla metod tego
    samego zespołu: FastTree dla lasu losowego, FastNet dla BaggingClassifier."""
    if isinstance(rf, BaggingClassifier):
        return _cached(rf, lambda: [FastNet(e, f, rf.n_features_in_) for e, f
                                    in zip(rf.estimators_, rf.estimators_features_)])
    return _cached(rf, lambda: [FastTree(e) for e in rf.estimators_])


def fast_reg_trees(rf: RandomForestRegressor) -> list[FastRegTree]:
    """Lista FastRegTree w kolejności rf.estimators_, wspólna dla metod tego samego lasu."""
    return _cached(rf, lambda: [FastRegTree(e) for e in rf.estimators_])
