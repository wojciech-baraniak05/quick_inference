"""Aliasy typów wspólne dla metod i benchmarku (opis: docs/kod/methods/types.md)."""
from typing import Any, Literal, get_args

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

Features = NDArray[np.float32]          # cechy w formacie drzew: float32, kształt (n, n_cech)
IntArray = NDArray[np.integer[Any]]     # głosy (n, l), indeksy klas, liczby drzew, progi
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Labels = NDArray[Any]                   # etykiety klas w typie rf.classes_
Prediction = tuple[Labels, IntArray]    # (y_pred, n_used) dla macierzy próbek
Order = Literal["fixed", "shuffled", "random"]
# tablica dla wszystkich klas | k najsilniejszych klas: lider i k - 1 rywali ("pair" = 2)
Multiclass = Literal["full", "pair"] | int
Calib = Literal["oob", "val"]           # dane kalibracji: uczące out-of-bag | zbiór walidacyjny
Task = Literal["classification", "regression"]
Forest = RandomForestClassifier | RandomForestRegressor

ORDERS: tuple[Order, ...] = get_args(Order)
CALIBS: tuple[Calib, ...] = get_args(Calib)
