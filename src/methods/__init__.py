"""Metody inferencji dla lasu losowego, każda w osobnym module (opis: docs/metody/, kod:
docs/kod/methods/)."""
from .base import (FastRegTree, FastTree, FixedVoting, InferenceMethod, SequentialPruning,
                   method_params, params_json)
from .glee import Glee
from .hyper import Hyper
from .ib_pruning import IBPruning, generate_table, stop_ib
from .margin import MarginEarlyStop, MarginPi, MarginWorstCase
from .own import Own
from .own_regression import OwnRegression
from .regression import (FullAveraging, GleeRegression, IBRegression, RegressionMethod,
                         SequentialRegression, SklearnRFReg)
from .registry import (FOREST_DATA, METHOD_TYPES, ForestData, build_method, build_methods,
                       method_type, methods_for_forest, uses_val)
from .voting import FullVoting, SklearnRF

__all__ = ["InferenceMethod", "FastTree", "FastRegTree", "FixedVoting", "SequentialPruning",
           "SklearnRF", "FullVoting", "IBPruning", "Hyper", "Glee", "MarginEarlyStop",
           "MarginPi", "MarginWorstCase", "Own",
           "RegressionMethod", "SequentialRegression", "SklearnRFReg", "FullAveraging",
           "IBRegression", "GleeRegression", "OwnRegression", "stop_ib", "generate_table",
           "METHOD_TYPES", "build_method", "build_methods", "FOREST_DATA", "ForestData",
           "methods_for_forest", "uses_val", "method_type", "method_params", "params_json"]
