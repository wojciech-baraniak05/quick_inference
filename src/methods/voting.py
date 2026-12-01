"""Metody odniesienia: pełny las bez przyspieszania."""
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .base import FixedVoting, FloatArray, InferenceMethod, IntArray, Labels, Prediction


class SklearnRF(InferenceMethod):
    """Oryginalny rf.predict: soft voting, czyli średnia prawdopodobieństw drzew."""

    name = "rf_sklearn"

    def predict_batch(self, X: ArrayLike) -> Prediction:
        y = self.rf.predict(X)
        return y, np.full(len(y), self.T)

    def predict_one(self, x: ArrayLike) -> tuple[Any, int]:
        return self.rf.predict(x)[0], self.T

    def predict_votes_batch(self, X: ArrayLike) -> tuple[Labels, IntArray, FloatArray]:
        """To samo co rf.predict (argmax rf.predict_proba), razem z rf.predict_proba: średnią
        prawdopodobieństw drzew (soft voting)."""
        proba = self.rf.predict_proba(X)
        return self.classes.take(np.argmax(proba, axis=1)), np.full(len(proba), self.T), proba

    def predict_votes_one(self, x: ArrayLike) -> tuple[Any, int, FloatArray]:
        proba = self.rf.predict_proba(x)[0]
        return self.classes.take(np.argmax(proba)), self.T, proba

    def proba_from_votes(self, votes: NDArray[Any], n_used: ArrayLike) -> FloatArray:
        return votes                                # predict_proba to już rozkład


class FullVoting(FixedVoting):
    """Hard voting wszystkich drzew: każde drzewo oddaje jeden głos."""

    name = "full_voting"
