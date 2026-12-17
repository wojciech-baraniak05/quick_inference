"""Metody odniesienia: pełny las bez przyspieszania, dla klasyfikacji i regresji
(opis: docs/kod/methods/reference.md)."""
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .base import ClassificationMethod, FitData, FixedVoting, RegressionMethod
from .trees import FastTree
from .types import Features, FloatArray, IntArray, Prediction


def mean_proba(trees: list[FastTree], X: Features) -> FloatArray:
    """Średnia prawdopodobieństw klas drzew (soft voting), kształt (n, l). Ta sama arytmetyka
    co RandomForestClassifier.predict_proba: suma po drzewach w kolejności rf.estimators_,
    potem podział przez ich liczbę, więc wynik jest identyczny."""
    proba = np.zeros((len(X), trees[0].leaf_proba.shape[1]))
    for tree in trees:
        proba += tree.predict_proba(X)
    proba /= len(trees)
    return proba


class SklearnRF(ClassificationMethod):
    """Predykcja lasu ze scikit-learn (rf.predict): soft voting, czyli średnia prawdopodobieństw
    wszystkich drzew. Liczona na FastTree (mean_proba), a nie przez rf.predict_proba: wynik
    jest ten sam, ale bez walidacji wejścia i joblib, które przy jednej próbce kosztują ok.
    10x więcej niż samo głosowanie (501 drzew: 12,8 ms zamiast 1,4 ms na próbkę), więc
    speedup_vs_rf porównuje reguły głosowania, a nie narzut wywołania scikit-learn."""

    name = "rf_sklearn"

    def _fit(self, data: FitData) -> None:
        super()._fit(data)
        self._require_trees("soft voting (rf.predict)")

    def _votes_batch(self, X: Features) -> tuple[FloatArray, IntArray]:
        """Rozkład rf.predict_proba w miejscu głosów, więc argmax to rf.predict."""
        proba = mean_proba(self.trees, X)
        return proba, np.full(len(proba), self.T)

    def _votes_one(self, x: Features) -> tuple[FloatArray, int]:
        return mean_proba(self.trees, x)[0], self.T

    def proba_from_votes(self, votes: NDArray[Any], n_used: ArrayLike) -> FloatArray:
        return votes                                # średnia prawdopodobieństw to już rozkład


class FullVoting(FixedVoting):
    """Hard voting wszystkich drzew: każde drzewo oddaje jeden głos."""

    name = "full_voting"


class FullAveraging(RegressionMethod):
    """Średnia wyjść wszystkich drzew, liczona drzewo po drzewie."""

    name = "full_averaging"

    def _mean_batch(self, X: Features) -> Prediction:
        total = np.zeros(len(X))
        for tree in self.trees:
            total += tree.predict(X)
        return total / self.T, np.full(len(X), self.T)

    def _mean_one(self, x: Features) -> tuple[float, int]:
        total = 0.0
        for tree in self.trees:
            total += tree.predict(x)[0]
        return total / self.T, self.T


class SklearnRFReg(FullAveraging):
    """Predykcja lasu regresyjnego ze scikit-learn (rf.predict): średnia wyjść wszystkich drzew,
    czyli to samo co FullAveraging (suma w kolejności rf.estimators_, potem podział przez T).
    Liczona na FastRegTree, a nie przez rf.predict: wynik jest ten sam, ale bez walidacji
    wejścia i joblib, które w scenariuszu online kosztują wielokrotnie więcej niż samo
    uśrednianie (jak SklearnRF)."""

    name = "rf_sklearn"
