"""Strojenie jednego zbioru: study Optuny (TPE), trial = las oceniany wewnętrzną walidacją
krzyżową, wiersz raportu z najlepszego trialu."""
from pathlib import Path
from typing import Any

import numpy as np
import optuna
from numpy.typing import NDArray
from optuna.trial import FrozenTrial, TrialState
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import get_scorer
from sklearn.model_selection import train_test_split

from quick_inference.types import FloatArray, Forest, Task

from benchmark.data import IntIndex, can_stratify, dataset_path, load_dataset, make_splits

from .config import TuningConfig
from .space import default_params, suggest_params

FINISHED = (TrialState.COMPLETE, TrialState.PRUNED)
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
    return X, y, n_rows


def check_labels(path: Path, cfg: TuningConfig, y: NDArray[Any]) -> None:
    """Scorer "f1" to F1 klasy 1: na etykietach innych niż {0, 1} (np. {1, 2}) sklearn liczy
    bez błędu F1 klasy, która nie jest klasą pozytywną, więc sprawdzamy przed trialami."""
    labels = np.unique(y).tolist()
    if cfg.metric == "f1" and labels != [0, 1]:
        raise ValueError(f"{path.stem}: metric 'f1' (F1 of class 1) needs labels {{0, 1}}, "
                         f"got {labels}; use 'f1_macro' for multiclass")


def make_forest(task: Task, n_trees: int, params: dict[str, Any], seed: int) -> Forest:
    """Las z parametrami trialu; ten sam seed we wszystkich trialach, więc triale różnią się
    tylko parametrami."""
    cls = RandomForestRegressor if task == "regression" else RandomForestClassifier
    return cls(n_estimators=n_trees, random_state=seed, n_jobs=-1, **params)


def cv_objective(trial: optuna.Trial, X: FloatArray, y: NDArray[Any], splits: Splits,
                 cfg: TuningConfig) -> float:
    """Średni wynik foldów; po każdym foldzie średnia dotąd trafia do prunera, który może
    przerwać słaby trial. Argumenty lasu trafiają do user_attrs["forest_params"] (raport
    bierze je stamtąd, bez dekodowania parametrów Optuny)."""
    params = suggest_params(trial, cfg.task)
    trial.set_user_attr("forest_params", params)
    scorer = get_scorer(cfg.metric)
    scores: list[float] = []
    for fold, (train, test) in enumerate(splits):
        rf = make_forest(cfg.task, cfg.n_trees, params, cfg.seed).fit(X[train], y[train])
        scores.append(float(scorer(rf, X[test], y[test])))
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


def _is_default(trial: FrozenTrial) -> bool:
    return bool(trial.user_attrs.get("default"))


def enqueue_default(study: optuna.Study, cfg: TuningConfig, n_features: int) -> None:
    """Domyślny las sklearn jako pierwszy trial (default_score), o ile study go jeszcze nie ma.
    Trial przerwany w trakcie zostaje w bazie jako RUNNING i nigdy się nie skończy, więc liczy
    się tylko zakończony albo czekający (dlatego nie enqueue_trial(skip_if_exists=True), które
    uznałoby taki trial za istniejący)."""
    if not any(_is_default(t) and t.state in (*FINISHED, TrialState.WAITING)
               for t in study.trials):
        study.enqueue_trial(default_params(cfg.task, n_features), user_attrs={"default": True})


def _print_trial(study: optuna.Study, trial: FrozenTrial) -> None:
    value = "pruned" if trial.state == TrialState.PRUNED else f"{trial.value:.4f}"
    print(f"    trial {trial.number}: {value} (best {study.best_value:.4f})", flush=True)


def _show(value: Any) -> Any:
    return "none" if value is None else value


def report_row(path: Path, cfg: TuningConfig, study: optuna.Study, n_rows: int,
               n_rows_used: int, n_features: int) -> dict[str, Any]:
    """Wiersz raportu z najlepszego trialu; parametry lasu z jego user_attrs["forest_params"]
    (None jako "none", class_weight tylko w klasyfikacji)."""
    trials = study.trials
    finished = [t for t in trials if t.state in FINISHED]
    best = study.best_trial
    default = next((t for t in trials if _is_default(t) and t.state == TrialState.COMPLETE),
                   None)
    return {
        "dataset": path.stem,
        "dataset_path": dataset_path(path),
        "task": cfg.task,
        "metric": cfg.metric,
        "n_rows": n_rows,
        "n_rows_used": n_rows_used,
        "n_features": n_features,
        "n_trials": len(finished),
        "n_pruned": sum(t.state == TrialState.PRUNED for t in finished),
        "best_trial": best.number,
        "score_mean": best.value,
        "score_std": float(np.std(best.user_attrs["fold_scores"], ddof=1)),
        "default_score": default.value if default is not None else float("nan"),
        **{k: _show(v) for k, v in best.user_attrs["forest_params"].items()},
        "n_trees": cfg.n_trees,
        "folds": cfg.folds,
        "seed": cfg.seed,
        # łączny czas zakończonych triali, także z poprzednich (przerwanych) przebiegów;
        # zakończony trial ma zawsze oba znaczniki czasu
        "time_s": sum(
            (t.datetime_complete - t.datetime_start).total_seconds()  # type: ignore[operator]
            for t in finished),
    }


def tune_dataset(path: Path, cfg: TuningConfig) -> dict[str, Any]:
    """Strojenie jednego zbioru do n_trials zakończonych triali (ukończone + ucięte, wliczając
    te z poprzednich przebiegów) i wiersz raportu z najlepszego trialu. Pierwszy trial to
    domyślny las sklearn (default_score). Zbiór, który ma już n_trials triali, nie jest
    liczony: jego wiersz jest odtwarzany z bazy."""
    X, y, n_rows = load_tuning_data(path, cfg)
    check_labels(path, cfg, y)
    stratified = can_stratify(y, cfg.task, cfg.folds)
    splits = [(train, test) for _, train, test
              in make_splits(y, cfg.seed, folds=cfg.folds, stratified=stratified)]
    study = open_study(path, cfg)
    enqueue_default(study, cfg, X.shape[1])

    finished = sum(t.state in FINISHED for t in study.trials)
    remaining = cfg.n_trials - finished
    print(f"{path.stem}: {len(y)} of {n_rows} rows, {X.shape[1]} features, "
          f"{finished} trials done, {max(remaining, 0)} to run", flush=True)
    if remaining > 0:
        study.optimize(lambda trial: cv_objective(trial, X, y, splits, cfg),
                       n_trials=remaining, callbacks=[_print_trial])

    row = report_row(path, cfg, study, n_rows, len(y), X.shape[1])
    params = ", ".join(f"{k}={row[k]}" for k in study.best_trial.user_attrs["forest_params"])
    print(f"  best {cfg.metric} = {row['score_mean']:.4f} +- {row['score_std']:.4f} "
          f"(default {row['default_score']:.4f}): {params}", flush=True)
    return row
