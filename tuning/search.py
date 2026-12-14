"""Strojenie jednego zbioru: study Optuny (TPE), trial = las oceniany wewnętrzną walidacją
krzyżową, wiersz raportu z najlepszego trialu."""
from pathlib import Path
from typing import Any

import numpy as np
import optuna
from numpy.typing import NDArray
from optuna.trial import FrozenTrial, TrialState
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import train_test_split

from quick_inference.types import FloatArray, Forest, Task

from benchmark.data import IntIndex, can_stratify, dataset_path, load_dataset, make_splits

from .config import Metric, TuningConfig
from .space import default_params, forest_params, suggest_params

FINISHED = (TrialState.COMPLETE, TrialState.PRUNED)
# kolumny parametrów w raporcie (class_weight tylko w klasyfikacji)
PARAM_COLUMNS = ("max_depth", "min_samples_leaf", "max_features", "max_samples", "class_weight")
Splits = list[tuple[IntIndex, IntIndex]]


def load_tuning_data(path: Path, cfg: TuningConfig) -> tuple[FloatArray, NDArray[Any], int]:
    """(X, y, liczba wierszy pliku): zbiór większy niż max_rows przycięty losowo do max_rows
    wierszy (w klasyfikacji warstwowo, o ile to możliwe), ziarno seed."""
    X, y = load_dataset(path, cfg.drop_columns)
    n_rows = len(y)
    if n_rows > cfg.max_rows:
        strata = y if can_stratify(y, cfg.task) else None
        keep, _ = train_test_split(np.arange(n_rows), train_size=cfg.max_rows,
                                   random_state=cfg.seed, stratify=strata)
        X, y = X[keep], y[keep]
    if cfg.metric == "f1" and set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError(f"{path.stem}: metric 'f1' (F1 of class 1) needs labels {{0, 1}}, "
                         f"got {np.unique(y).tolist()}; use 'f1_macro' for multiclass")
    return X, y, n_rows


def make_forest(task: Task, n_trees: int, params: dict[str, Any], seed: int) -> Forest:
    """Las z parametrami trialu; ten sam seed we wszystkich trialach, więc triale różnią się
    tylko parametrami."""
    cls = RandomForestRegressor if task == "regression" else RandomForestClassifier
    return cls(n_estimators=n_trees, random_state=seed, n_jobs=-1, **params)


def score(metric: Metric, y_true: NDArray[Any], y_pred: NDArray[Any]) -> float:
    if metric == "f1":
        return float(f1_score(y_true, y_pred, pos_label=1, zero_division=0.0))
    if metric == "f1_macro":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0.0))
    return float(r2_score(y_true, y_pred))


def cv_objective(trial: optuna.Trial, X: FloatArray, y: NDArray[Any], splits: Splits,
                 cfg: TuningConfig) -> float:
    """Średni wynik foldów; po każdym foldzie średnia dotąd trafia do prunera, który może
    przerwać słaby trial."""
    params = suggest_params(trial, cfg.task)
    scores: list[float] = []
    for fold, (train, test) in enumerate(splits):
        rf = make_forest(cfg.task, cfg.n_trees, params, cfg.seed).fit(X[train], y[train])
        scores.append(score(cfg.metric, y[test], rf.predict(X[test])))
        trial.report(float(np.mean(scores)), fold)
        if trial.should_prune():
            raise optuna.TrialPruned()
    trial.set_user_attr("fold_scores", scores)
    return float(np.mean(scores))


def open_study(path: Path, cfg: TuningConfig) -> optuna.Study:
    """Study zbioru w bazie SQLite obok raportu (nazwa = dataset_path), wczytane, jeśli już
    jest. Ustawienia configu są zapisane w study: wznowienie z innymi to błąd."""
    cfg.storage_path.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        storage=f"sqlite:///{cfg.storage_path.as_posix()}",
        study_name=dataset_path(path),
        direction="maximize",
        # constant_liar=False: triale idą po kolei, a trial RUNNING po przerwanym przebiegu
        # nie może udawać trwającego i psuć próbkowania
        sampler=optuna.samplers.TPESampler(seed=cfg.seed, multivariate=True, group=True,
                                           constant_liar=False),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10),
        load_if_exists=True,
    )
    stored = study.user_attrs.get("config")
    if stored is None:
        study.set_user_attr("config", cfg.identity())
    elif stored != cfg.identity():
        raise ValueError(f"{path.stem}: study in {cfg.storage_path} was made with other "
                         f"settings {stored}, config has {cfg.identity()}; change out_file "
                         f"or delete the study's database")
    return study


def _print_trial(study: optuna.Study, trial: FrozenTrial) -> None:
    value = "pruned" if trial.state == TrialState.PRUNED else f"{trial.value:.4f}"
    print(f"    trial {trial.number}: {value} (best {study.best_value:.4f})", flush=True)


def _show(value: Any) -> Any:
    return "none" if value is None else value


def tune_dataset(path: Path, cfg: TuningConfig) -> dict[str, Any]:
    """Strojenie jednego zbioru do n_trials zakończonych triali (ukończone + ucięte, wliczając
    te z poprzednich przebiegów) i wiersz raportu z najlepszego trialu. Pierwszy trial to
    domyślny las sklearn (default_score)."""
    X, y, n_rows = load_tuning_data(path, cfg)
    stratified = can_stratify(y, cfg.task, cfg.folds)
    splits = [(train, test) for _, train, test
              in make_splits(y, cfg.seed, folds=cfg.folds, stratified=stratified)]
    study = open_study(path, cfg)

    if not any(t.user_attrs.get("default") and t.state in (*FINISHED, TrialState.WAITING)
               for t in study.trials):
        study.enqueue_trial(default_params(cfg.task, X.shape[1]), user_attrs={"default": True})
    finished = sum(t.state in FINISHED for t in study.trials)
    remaining = cfg.n_trials - finished
    print(f"{path.stem}: {len(y)} of {n_rows} rows, {X.shape[1]} features, "
          f"{finished} trials done, {max(remaining, 0)} to run", flush=True)
    if remaining > 0:
        study.optimize(lambda trial: cv_objective(trial, X, y, splits, cfg),
                       n_trials=remaining, callbacks=[_print_trial])

    trials = study.trials
    best = study.best_trial
    default = next((t for t in trials
                    if t.user_attrs.get("default") and t.state == TrialState.COMPLETE), None)
    params = forest_params(best.params, cfg.task)
    return {
        "dataset": path.stem,
        "dataset_path": dataset_path(path),
        "task": cfg.task,
        "metric": cfg.metric,
        "n_rows": n_rows,
        "n_rows_used": len(y),
        "n_features": X.shape[1],
        "n_trials": sum(t.state in FINISHED for t in trials),
        "n_pruned": sum(t.state == TrialState.PRUNED for t in trials),
        "best_trial": best.number,
        "score_mean": best.value,
        "score_std": float(np.std(best.user_attrs["fold_scores"], ddof=1)),
        "default_score": default.value if default is not None else float("nan"),
        **{k: _show(params[k]) for k in PARAM_COLUMNS if k in params},
        "n_trees": cfg.n_trees,
        "folds": cfg.folds,
        "seed": cfg.seed,
        # łączny czas zakończonych triali, także z poprzednich (przerwanych) przebiegów
        "time_s": sum((t.datetime_complete - t.datetime_start).total_seconds()
                      for t in trials if t.state in FINISHED
                      and t.datetime_complete is not None and t.datetime_start is not None),
    }
