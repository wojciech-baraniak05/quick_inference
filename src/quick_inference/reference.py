"""Metody odniesienia: pełny las bez przyspieszania, dla klasyfikacji i regresji
(opis: docs/kod/methods/reference.md)."""
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .base import FixedVoting, InferenceMethod, RegressionMethod
from .trees import FastTree
from .types import Features, FloatArray, IntArray, Labels, Prediction


def mean_proba(trees: list[FastTree], X: Features) -> FloatArray:
    """Średnia prawdopodobieństw klas drzew (soft voting), kształt (n, l). Ta sama arytmetyka
    co RandomForestClassifier.predict_proba: suma po drzewach w kolejności rf.estimators_,
    potem podział przez ich liczbę, więc wynik jest identyczny."""
    proba = np.zeros((len(X), trees[0].leaf_proba.shape[1]))
    for tree in trees:
        proba += tree.predict_proba(X)
    proba /= len(trees)
    return proba


class SklearnRF(InferenceMethod):
    """Predykcja lasu ze scikit-learn (rf.predict): soft voting, czyli średnia prawdopodobieństw
    wszystkich drzew. Liczona na FastTree (mean_proba), a nie przez rf.predict_proba: wynik
    jest ten sam, ale bez walidacji wejścia i joblib, które przy jednej próbce kosztują ok.
    10x więcej niż samo głosowanie (501 drzew: 12,8 ms zamiast 1,4 ms na próbkę), więc
    speedup_vs_rf porównuje reguły głosowania, a nie narzut wywołania scikit-learn."""

    name = "rf_sklearn"

    def predict_votes_batch(self, X: ArrayLike) -> tuple[Labels, IntArray, FloatArray]:
        """To samo co rf.predict (argmax rf.predict_proba), razem z rozkładem rf.predict_proba
        w miejscu głosów."""
        proba = mean_proba(self.trees, self._X32(X))
        return self.classes.take(np.argmax(proba, axis=1)), np.full(len(proba), self.T), proba

    def predict_votes_one(self, x: ArrayLike) -> tuple[Any, int, FloatArray]:
        proba = mean_proba(self.trees, self._X32(x))[0]
        return self.classes.take(np.argmax(proba)), self.T, proba

    def predict_batch(self, X: ArrayLike) -> Prediction:
        y, n_used, _ = self.predict_votes_batch(X)
        return y, n_used

    def predict_one(self, x: ArrayLike) -> tuple[Any, int]:
        y, n_used, _ = self.predict_votes_one(x)
        return y, n_used

    def proba_from_votes(self, votes: NDArray[Any], n_used: ArrayLike) -> FloatArray:
        return votes                                # średnia prawdopodobieństw to już rozkład


class FullVoting(FixedVoting):
    """Hard voting wszystkich drzew: każde drzewo oddaje jeden głos."""

    name = "full_voting"


class FullAveraging(RegressionMethod):
    """Średnia wyjść wszystkich drzew, liczona drzewo po drzewie."""

    name = "full_averaging"

    def predict_batch(self, X: ArrayLike) -> Prediction:
        X = self._X32(X)
        total = np.zeros(len(X))
        for tree in self.trees:
            total += tree.predict(X)
        return total / self.T, np.full(len(X), self.T)

    def predict_one(self, x: ArrayLike) -> tuple[Any, int]:
        x = self._X32(x)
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
