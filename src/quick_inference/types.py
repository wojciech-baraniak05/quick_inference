"""Aliasy typów wspólne dla metod i benchmarku (opis: docs/kod/methods/types.md)."""
from collections.abc import Callable, Mapping
from typing import Any, Literal, get_args

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, RandomForestRegressor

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
# przyrostek nazwy dla wartości parametru: {wartość: przyrostek} albo funkcja (multiclass)
Suffix = Mapping[Any, str] | Callable[[Any], str]
# zespół: las losowy albo bagging modeli liniowych / MLP (członkowie: trees.FastNet)
Forest = RandomForestClassifier | RandomForestRegressor | BaggingClassifier

ORDERS: tuple[Order, ...] = get_args(Order)
CALIBS: tuple[Calib, ...] = get_args(Calib)
CALIB_SUFFIX: dict[Calib, str] = {"oob": "", "val": "_val"}    # Hyper, Own, metody MARGIN
