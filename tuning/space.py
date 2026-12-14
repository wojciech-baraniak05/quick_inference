"""Przestrzeń przeszukiwania: hiperparametry RandomForestClassifier / RandomForestRegressor
(poza n_estimators, stałym w configu)."""
import math
from typing import Any

import optuna

from quick_inference.types import Task

CLASS_WEIGHTS = (None, "balanced", "balanced_subsample")
MAX_FEATURES_RANGE = (0.05, 1.0)        # ułamek cech losowanych w węźle


def suggest_params(trial: optuna.Trial, task: Task) -> dict[str, Any]:
    """Argumenty lasu dla jednego trialu. max_depth jest warunkowy: depth_limited = False
    to drzewa bez limitu głębokości (None)."""
    limited = trial.suggest_categorical("depth_limited", [True, False])
    params: dict[str, Any] = {
        "max_depth": trial.suggest_int("max_depth", 2, 40, log=True) if limited else None,
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50, log=True),
        "max_features": trial.suggest_float("max_features", *MAX_FEATURES_RANGE, log=True),
        "max_samples": trial.suggest_float("max_samples", 0.1, 1.0),
    }
    if task == "classification":
        params["class_weight"] = trial.suggest_categorical("class_weight", CLASS_WEIGHTS)
    return params


def default_params(task: Task, n_features: int) -> dict[str, Any]:
    """Domyślny las sklearn zapisany w tej przestrzeni (parametry Optuny, do enqueue_trial):
    max_features "sqrt" w klasyfikacji to ułamek sqrt(p) / p (sklearn bierze
    int(ułamek * p) = int(sqrt(p)) cech, tyle samo co dla "sqrt"), w regresji 1.0;
    max_samples None = 1.0. Dla p > 400 ułamek wychodzi poza zakres i jest przycinany do 0.05."""
    lo, hi = MAX_FEATURES_RANGE
    features = math.sqrt(n_features) / n_features if task == "classification" else 1.0
    params: dict[str, Any] = {"depth_limited": False, "min_samples_leaf": 1,
                              "max_features": min(max(features, lo), hi), "max_samples": 1.0}
    if task == "classification":
        params["class_weight"] = None
    return params


def forest_params(params: dict[str, Any], task: Task) -> dict[str, Any]:
    """Argumenty lasu z parametrów Optuny (np. FrozenTrial.params): odwrotność kodowania
    max_depth w suggest_params."""
    out = {k: v for k, v in params.items() if k != "depth_limited"}
    if not params["depth_limited"]:
        out["max_depth"] = None
    if task == "classification":
        out.setdefault("class_weight", None)
    return out
