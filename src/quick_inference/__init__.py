"""Wczesne zatrzymanie inferencji lasu losowego: metody, każda w osobnym module (opis:
docs/metody/, kod: docs/kod/methods/). Benchmark i skrypty danych są poza pakietem
(benchmark/, data_generate/ w repozytorium)."""
from .base import (ClassificationMethod, FixedVoting, InferenceMethod, RegressionMethod,
                   SequentialPruning, method_params, params_json)
from .glee import Glee
from .glee_regression import GleeRegression
from .hyper import Hyper
from .ib_pruning import IBPruning, generate_table
from .margin import MarginEarlyStop, MarginPi, MarginWorstCase
from .own import Own
from .own_regression import OwnRegression
from .reference import FullAveraging, FullVoting, SklearnRF, SklearnRFReg
from .registry import METHOD_TYPES, build_method, method_type
from .regression import SequentialRegression
from .softmax import SoftmaxStop
from .trees import FastNet, FastRegTree, FastTree

