"""Wczesne zatrzymanie inferencji lasu losowego: metody, każda w osobnym module (opis:
docs/metody/, kod: docs/kod/methods/). Benchmark i skrypty danych są poza pakietem
(benchmark/, data_generate/ w repozytorium)."""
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
from .registry import METHOD_TYPES, build_method, method_type
from .voting import FullVoting, SklearnRF

