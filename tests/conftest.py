"""Wspólne dane, lasy i wyniki odniesienia dla testów biblioteki quick_inference.

Zasada całego zestawu (docs/Testy.md): wartość oczekiwana nigdy nie pochodzi z kodu, który
jest testowany. Funkcje pomocnicze poniżej liczą odniesienie wyłącznie przez publiczne API
scikit-learn (predict każdego drzewa, rf.predict, rf.estimators_samples_), niezależnie od
FastTree i od prywatnych atrybutów lasu, z których korzysta biblioteka.

Lasy są małe (T = 51: nieparzyste, a tablice T51_L2_pi95.npz i T51_L3_pi95.npz są
w pakiecie), żeby cały zestaw liczył się szybko. Etykiety klas celowo nie są kolejnymi
liczbami 0..l-1: napisy ("neg", "pos") i liczby z przerwami (3, 7, 10) ujawniają pomyłkę
indeks klasy / etykieta."""
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split

T = 51


@dataclass
class Case:
    rf: Any
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def _split(X, y, seed):
    """Test 30%, z reszty walidacja 20%."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2,
                                                      random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def classification_case(n_classes: int, labels: np.ndarray, seed: int, n_samples: int = 900,
                        max_depth: int | None = 4) -> Case:
    X, y = make_classification(n_samples=n_samples, n_features=8, n_informative=5,
                               n_redundant=1, n_classes=n_classes, n_clusters_per_class=1,
                               class_sep=1.0, flip_y=0.05, random_state=seed)
    y = labels[y]
    X_train, X_val, X_test, y_train, y_val, y_test = _split(X, y, seed)
    rf = RandomForestClassifier(n_estimators=T, max_depth=max_depth, random_state=seed)
    rf.fit(X_train, y_train)
    return Case(rf, X_train, y_train, X_val, y_val, X_test, y_test)


@pytest.fixture(scope="session")
def binary() -> Case:
    """Dwie klasy o etykietach-napisach."""
    return classification_case(2, np.array(["neg", "pos"]), seed=1)


@pytest.fixture(scope="session")
def three() -> Case:
    """Trzy klasy o etykietach 3, 7, 10."""
    return classification_case(3, np.array([3, 7, 10]), seed=2)


@pytest.fixture(scope="session")
def five() -> Case:
    """Pięć klas: tylko do błędów rozmiaru (brak tablicy IB L5 dla T = 51, za dużo stanów
    HYPER)."""
    return classification_case(5, np.array([-2, 0, 1, 5, 9]), seed=3, n_samples=1000)


@pytest.fixture(scope="session")
def regression() -> Case:
    X, y = make_regression(n_samples=700, n_features=6, n_informative=4, noise=10.0,
                           random_state=4)
    X_train, X_val, X_test, y_train, y_val, y_test = _split(X, y, 4)
    rf = RandomForestRegressor(n_estimators=T, max_depth=5, random_state=4)
    rf.fit(X_train, y_train)
    return Case(rf, X_train, y_train, X_val, y_val, X_test, y_test)


# --- odniesienie przez scikit-learn (bez FastTree) ---------------------------------------------

def tree_preds(rf, X) -> np.ndarray:
    """(T, n): indeks klasy każdego drzewa dla każdej próbki. Drzewa lasu sklearn uczą się na
    zakodowanych etykietach, więc e.predict zwraca indeks w rf.classes_ (jako float)."""
    X = np.asarray(X, dtype=np.float64)
    return np.stack([e.predict(X).astype(int) for e in rf.estimators_])


def tree_probas(rf, X) -> np.ndarray:
    """(T, n, l): predict_proba każdego drzewa."""
    X = np.asarray(X, dtype=np.float64)
    return np.stack([e.predict_proba(X) for e in rf.estimators_])


def reg_tree_outputs(rf, X) -> np.ndarray:
    """(T, n): wyjście każdego drzewa regresyjnego."""
    X = np.asarray(X, dtype=np.float64)
    return np.stack([e.predict(X) for e in rf.estimators_])


def vote_counts(pred: np.ndarray, l: int) -> np.ndarray:
    """pred (m, n) indeksów klas (-1 pomijane) -> głosy (n, l)."""
    return np.stack([(pred == c).sum(axis=0) for c in range(l)], axis=1)


def prefix_votes(pred: np.ndarray, n_used: np.ndarray, l: int,
                 order: np.ndarray | None = None) -> np.ndarray:
    """Głosy (n, l) pierwszych n_used[i] drzew (w kolejności order, domyślnie lasu) dla
    każdej próbki i."""
    if order is not None:
        pred = pred[order]
    asked = np.arange(len(pred))[:, None] < np.asarray(n_used)[None, :]
    return vote_counts(np.where(asked, pred, -1), l)


def hard_vote(rf, X, trees=None) -> np.ndarray:
    """Etykiety z hard votingu wybranych drzew (domyślnie wszystkich); remis -> niższy
    indeks klasy (argmax), jak w pełnym głosowaniu."""
    pred = tree_preds(rf, X)
    if trees is not None:
        pred = pred[np.asarray(trees)]
    return rf.classes_[vote_counts(pred, len(rf.classes_)).argmax(axis=1)]


def oob_mask(rf, n_train: int) -> np.ndarray:
    """(T, n_train): True, gdy drzewo nie widziało próbki przy uczeniu. Z publicznego
    rf.estimators_samples_ (biblioteka używa prywatnego rf._get_estimators_indices)."""
    mask = np.ones((len(rf.estimators_), n_train), dtype=bool)
    for i, in_bag in enumerate(rf.estimators_samples_):
        mask[i, in_bag] = False
    return mask


def binomial_slack(p: float, n: int) -> float:
    """3 odchylenia standardowe odsetka z n prób przy prawdopodobieństwie p."""
    return 3 * np.sqrt(p * (1 - p) / n)
