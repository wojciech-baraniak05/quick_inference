"""Rejestr metod: klucz typu -> klasa, budowa metody ze słownika parametrów (np. bloku
[[methods]] configu benchmarku)."""
from collections.abc import Mapping
from typing import Any

from .base import InferenceMethod
from .glee import Glee
from .glee_regression import GleeRegression
from .hyper import Hyper
from .ib_pruning import IBPruning
from .margin import MarginEarlyStop, MarginPi, MarginWorstCase
from .own import Own
from .own_regression import OwnRegression
from .reference import FullAveraging, FullVoting, SklearnRF, SklearnRFReg
from .softmax import SoftmaxStop

MethodSpec = Mapping[str, Any]      # np. {"type": "ib_pruning", "pi": 0.98, "enabled": True}

# rf_sklearn (SklearnRF / SklearnRFReg) nie ma klucza: w benchmarku włącza go
# sklearn_soft_voting
METHOD_TYPES: dict[str, type[InferenceMethod]] = {
    FullVoting.name: FullVoting,
    "ib_pruning": IBPruning,
    "hyper": Hyper,
    "glee": Glee,
    "margin": MarginEarlyStop,
    "margin_pi": MarginPi,
    "margin_wc": MarginWorstCase,
    "own": Own,
    "softmax": SoftmaxStop,
    # regresja
    FullAveraging.name: FullAveraging,
    "glee_reg": GleeRegression,
    "own_reg": OwnRegression,
}


# klasa -> klucz typu; rf_sklearn ma klucz, choć nie da się go zbudować z [[methods]]
_TYPE_KEYS: dict[type[InferenceMethod], str] = {
    **{cls: key for key, cls in METHOD_TYPES.items()},
    SklearnRF: SklearnRF.name,
    SklearnRFReg: SklearnRF.name,
}


def method_type(method: InferenceMethod) -> str:
    """Klucz typu metody (kolumna method_type pliku wyników): klucz METHOD_TYPES, dla
    rf_sklearn "rf_sklearn", dla klasy spoza rejestru (także podklasy) nazwa klasy."""
    return _TYPE_KEYS.get(type(method), type(method).__name__)


def build_method(spec: MethodSpec) -> InferenceMethod:
    """Klucze poza type i enabled są argumentami konstruktora klasy METHOD_TYPES[type]."""
    spec = dict(spec)
    method_type = spec.pop("type", None)
    spec.pop("enabled", None)
    if method_type not in METHOD_TYPES:
        raise ValueError(f"unknown method type {method_type!r}, "
                         f"expected one of {list(METHOD_TYPES)}")
    try:
        return METHOD_TYPES[method_type](**spec)
    except TypeError as e:
        raise ValueError(f"bad parameters for {method_type!r}: {e}") from None
