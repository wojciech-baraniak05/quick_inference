"""Metody według configu benchmarku: bloki [[methods]] dla zadania, rf_sklearn
(sklearn_soft_voting) i podział metod między lasy przy zbiorze walidacyjnym."""
from collections.abc import Iterable, Sequence
from typing import Literal, get_args

from quick_inference import (METHOD_TYPES, FullAveraging, FullVoting, InferenceMethod, SklearnRF,
                             SklearnRFReg, build_method)
from quick_inference.base import Task
from quick_inference.registry import MethodSpec

# na jakich danych uczono las (kolumna train_set): "train" - cała część ucząca (metody out-of-bag i bez kalibracji),
# "train_no_val" - część ucząca bez zbioru walidacyjnego (metody z calib = "val")
TrainSet = Literal["train", "train_no_val"]
TRAIN_SETS: tuple[TrainSet, ...] = get_args(TrainSet)
# metody odniesienia (agree_*, speedup_vs_*): potrzebne przy każdym lesie
REFERENCE_TYPES = (SklearnRF, SklearnRFReg, FullVoting, FullAveraging)


def build_methods(specs: Iterable[MethodSpec], sklearn_soft_voting: bool = True,
                  task: Task = "classification") -> list[InferenceMethod]:
    """Nowe (niedopasowane) metody według configu dla zadania task; bloki metod innego
    zadania są pomijane. rf_sklearn idzie na początek listy."""
    rf_sklearn: InferenceMethod = SklearnRFReg() if task == "regression" else SklearnRF()
    methods: list[InferenceMethod] = [rf_sklearn] if sklearn_soft_voting else []
    for s in specs:
        if s.get("type") == SklearnRF.name:
            raise ValueError(f"'{SklearnRF.name}' is enabled by benchmark.sklearn_soft_voting, "
                             f"not by [[methods]]")
        # typ decyduje o zadaniu, więc bloki innego zadania nie są nawet tworzone
        method_task = getattr(METHOD_TYPES.get(s.get("type")), "task", task)
        if s.get("enabled", True) and method_task == task:
            methods.append(build_method(s))
    names = [m.name for m in methods]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"duplicate method names: {duplicates} (give them different 'name')")
    if not methods:
        raise ValueError(f"no methods selected (task: {task})")
    return methods


def uses_val(method: InferenceMethod) -> bool:
    """Czy metoda kalibruje się na zbiorze walidacyjnym (calib = "val")."""
    return getattr(method, "calib", None) == "val"


def methods_for_forest(methods: Sequence[InferenceMethod],
                       train_set: TrainSet) -> list[InferenceMethod]:
    """Metody dla lasu uczonego na train_set: "train" - wszystkie poza calib = "val",
    "train_no_val" - tylko calib = "val". Metody odniesienia (rf_sklearn, full_voting,
    full_averaging) idą do obu, żeby agree_full i speedup_vs_full były liczone względem
    lasu, którego metoda używa; potrzebne są więc osobne instancje dla każdego lasu."""
    if train_set not in TRAIN_SETS:
        raise ValueError(f"train_set must be one of {TRAIN_SETS}, got {train_set!r}")
    want_val = train_set == "train_no_val"
    return [m for m in methods if isinstance(m, REFERENCE_TYPES) or uses_val(m) == want_val]
