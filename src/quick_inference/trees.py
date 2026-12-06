"""Drzewa lasu bez narzutu walidacji scikit-learn, wspólne dla metod tego samego lasu
(opis: docs/kod/methods/trees.md)."""
from collections.abc import Callable
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
from numpy.typing import ArrayLike
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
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


_FAST_TREES: WeakKeyDictionary[Forest, tuple[list[Any], list[Any]]] = WeakKeyDictionary()


def _fast_trees(rf: Forest, tree_cls: type[FastTree] | type[FastRegTree]) -> list[Any]:
    cached = _FAST_TREES.get(rf)
    if cached is None or cached[0] is not rf.estimators_:   # nowy las albo uczony ponownie
        cached = (rf.estimators_, [tree_cls(e) for e in rf.estimators_])
        _FAST_TREES[rf] = cached
    return cached[1]


def fast_trees(rf: RandomForestClassifier) -> list[FastTree]:
    """Lista FastTree w kolejności rf.estimators_, wspólna dla metod tego samego lasu."""
    return _fast_trees(rf, FastTree)


def fast_reg_trees(rf: RandomForestRegressor) -> list[FastRegTree]:
    """Lista FastRegTree w kolejności rf.estimators_, wspólna dla metod tego samego lasu."""
    return _fast_trees(rf, FastRegTree)
