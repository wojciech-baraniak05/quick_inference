"""Generuje syntetyczne zbiory danych (.parquet) do data/generated/ i ich opis
data/generated/manifest.csv:  python -m quick_inference.datasets.generate

Każdy zbiór ma własne ziarno (dataset_seed): zbiory o tych samych parametrach, np.
noisy_labels i outliers, nie dzielą wierszy, a dodanie zbioru nie zmienia pozostałych. Małe
zbiory kontrolne (SANITY) trafiają do data/generated/sanity/, poza foldery zadań."""
import json
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_friedman1, make_regression

from ..benchmark.config import config_seed
from ..paths import GENERATED_DIR as DATA_DIR

SEED = config_seed()          # seed z config.toml w katalogu głównym

Params = dict[str, Any]         # argumenty generatora scikit-learn dla jednego zbioru

BINARY: dict[str, Params] = {
    "binary_small": dict(n_samples=1_000, n_features=10, n_informative=5, n_redundant=2, n_classes=2, flip_y=0.02),
    "binary_large": dict(n_samples=500_000, n_features=20, n_informative=10, n_redundant=5, n_classes=2, flip_y=0.02),
    "imbalanced": dict(n_samples=10_000, n_features=20, n_informative=8, n_redundant=4, n_classes=2, weights=[0.95, 0.05], flip_y=0.02),
    "binary_check": dict(n_samples=100_000, n_features=5, n_informative=5, n_redundant=0, n_classes=2, flip_y=0.02),
    "binary_multi_features": dict(n_samples=50_000, n_features=100, n_informative=50, n_redundant=10, n_classes=2, flip_y=0.02),
    "noisy_labels": dict(n_samples=20_000, n_features=20, n_informative=10, n_redundant=4, n_classes=2, flip_y=0.25),
    "hard_nonlinear": dict(n_samples=20_000, n_features=10, n_informative=6, n_redundant=0, n_classes=2, n_clusters_per_class=6, class_sep=0.5),
    "rare_event": dict(n_samples=200_000, n_features=30, n_informative=10, n_redundant=5, n_classes=2, weights=[0.995, 0.005], flip_y=0.0),
    "collinear_unscaled": dict(n_samples=20_000, n_features=40, n_informative=8, n_redundant=24, n_repeated=4, n_classes=2, shift=None, scale=None),
    "outliers": dict(n_samples=20_000, n_features=20, n_informative=10, n_redundant=4, n_classes=2, flip_y=0.02),
}
MULTICLASS: dict[str, Params] = {
    "multi_small": dict(n_samples=1_000, n_features=10, n_informative=5, n_redundant=2, n_classes=4, flip_y=0.02),
    "multi_large": dict(n_samples=500_000, n_features=20, n_informative=10, n_redundant=5, n_classes=5, flip_y=0.02),
    "multi_imbalanced": dict(n_samples=10_000, n_features=20, n_informative=8, n_redundant=4, n_classes=4, weights=[0.7, 0.2, 0.07, 0.03], flip_y=0.02),
    "multi_check": dict(n_samples=100_000, n_features=5, n_informative=5, n_redundant=0, n_classes=3, flip_y=0.02),
    "multi_multi_features": dict(n_samples=50_000, n_features=100, n_informative=50, n_redundant=10, n_classes=5, flip_y=0.02),
    "multi_many_classes": dict(n_samples=50_000, n_features=30, n_informative=15, n_redundant=5, n_classes=20, n_clusters_per_class=1, flip_y=0.02),
    "multi_noisy_labels": dict(n_samples=20_000, n_features=20, n_informative=10, n_redundant=4, n_classes=5, flip_y=0.25),
    "multi_hard_nonlinear": dict(n_samples=20_000, n_features=10, n_informative=6, n_redundant=0, n_classes=4, n_clusters_per_class=6, class_sep=0.5),
    "multi_rare_class": dict(n_samples=200_000, n_features=30, n_informative=10, n_redundant=5, n_classes=3, weights=[0.95, 0.045, 0.005], flip_y=0.0),
    "multi_collinear_unscaled": dict(n_samples=20_000, n_features=40, n_informative=8, n_redundant=24, n_repeated=4, n_classes=4, shift=None, scale=None),
    "multi_outliers": dict(n_samples=20_000, n_features=20, n_informative=10, n_redundant=4, n_classes=4, flip_y=0.02),
}
REGRESSION: dict[str, Params] = {
    "reg_small": dict(n_samples=1_000, n_features=10, n_informative=5, noise=10.0),
    "reg_large": dict(n_samples=500_000, n_features=20, n_informative=10, noise=10.0),
    "reg_check": dict(n_samples=100_000, n_features=5, n_informative=5, noise=1.0),
    "reg_multi_features": dict(n_samples=50_000, n_features=100, n_informative=50, noise=10.0),
    "reg_noisy": dict(n_samples=20_000, n_features=20, n_informative=10, noise=100.0),
    # effective_rank: macierz cech niskiego rzędu -> silnie skorelowane cechy
    "reg_collinear": dict(n_samples=20_000, n_features=40, n_informative=8, effective_rank=5, tail_strength=0.1, noise=5.0),
    "reg_outliers": dict(n_samples=20_000, n_features=20, n_informative=10, noise=10.0),
}
# make_regression jest liniowe, więc nieliniową zależność daje Friedman #1
# (używa tylko pierwszych 5 cech)
NONLINEAR_REGRESSION: dict[str, Params] = {
    "reg_hard_nonlinear": dict(n_samples=20_000, n_features=10, noise=1.0),
}
# (generator, zbiory, zadanie = podfolder w DATA_DIR)
GENERATORS: list[tuple[Callable[..., Any], dict[str, Params], str]] = [
    (make_classification, BINARY, "binary"),
    (make_classification, MULTICLASS, "multiclass"),
    (make_regression, REGRESSION, "regression"),
    (make_friedman1, NONLINEAR_REGRESSION, "regression"),
]
# fraction: odsetek wierszy z outlierami, scale: siła zaburzenia w odchyleniach std cechy
OUTLIERS: dict[str, dict[str, float]] = {
    "outliers": dict(fraction=0.02, scale=10.0),
    "multi_outliers": dict(fraction=0.02, scale=10.0),
    "reg_outliers": dict(fraction=0.02, scale=10.0),
}
# zbiory kontrolne (małe albo łatwe, do sprawdzenia działania): data/generated/sanity/,
# więc nie wchodzą do wyników folderów binary / multiclass / regression
SANITY = {"binary_small", "binary_check", "multi_small", "multi_check", "reg_small", "reg_check"}
SUBDIRS = ("binary", "multiclass", "regression", "sanity")
MANIFEST = DATA_DIR / "manifest.csv"


def dataset_seed(name: str) -> int:
    """Ziarno zbioru: stałe dla (SEED, name), różne dla różnych nazw. crc32, a nie hash(),
    bo hash napisu zmienia się między uruchomieniami Pythona."""
    return int(np.random.SeedSequence([SEED, zlib.crc32(name.encode())]).generate_state(1)[0])


def add_outliers(X: np.ndarray, fraction: float, scale: float, seed: int) -> None:
    """Dodaje w miejscu szum normalny o odchyleniu scale * std cechy do fraction wierszy X."""
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(X), size=int(fraction * len(X)), replace=False)
    X[rows] += rng.normal(0, scale * X.std(axis=0), size=(len(rows), X.shape[1]))


def remove_stale(keep: set[Path]) -> None:
    """Usuwa z podfolderów SUBDIRS pliki .parquet, których skrypt nie generuje (zbiory
    usunięte albo przeniesione, np. binary_small do sanity/), żeby folder nie mieszał starych
    zbiorów z nowymi."""
    for subdir in SUBDIRS:
        for path in sorted((DATA_DIR / subdir).glob("*.parquet")):
            if path not in keep:
                path.unlink()
                print(f"removed {subdir}/{path.name}: not generated by this script")


def main() -> None:
    manifest: list[dict[str, Any]] = []
    for generator, datasets, task in GENERATORS:
        for name, params in datasets.items():
            seed = dataset_seed(name)
            X, y = generator(**params, random_state=seed)
            if name in OUTLIERS:
                add_outliers(X, **OUTLIERS[name], seed=seed)

            df = pd.DataFrame(X).add_prefix("f")
            df["target"] = y
            subdir = "sanity" if name in SANITY else task
            path = DATA_DIR / subdir / f"{name}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=False)

            n_classes = None if task == "regression" else len(np.unique(y))
            classes = "" if n_classes is None else f", {n_classes} classes"
            print(f"saved {subdir}/{name}.parquet: {len(X):,} rows, {X.shape[1]} features{classes}")
            # params: argumenty generatora (bez random_state = seed); zbiory z outlierami
            # mają dodatkowo klucz "outliers" z argumentami add_outliers
            described = dict(params, outliers=OUTLIERS[name]) if name in OUTLIERS else params
            manifest.append(dict(name=name, path=path.relative_to(DATA_DIR.parent).as_posix(),
                                 task=task, generator=generator.__name__,
                                 params=json.dumps(described, sort_keys=True), seed=seed,
                                 rows=len(X), n_features=X.shape[1], n_classes=n_classes))

    remove_stale({DATA_DIR.parent / m["path"] for m in manifest})
    table = pd.DataFrame(manifest).astype({"n_classes": "Int64"})
    tmp = MANIFEST.with_suffix(".tmp")      # plik tymczasowy i podmiana: zapis jest atomowy
    table.to_csv(tmp, index=False)
    tmp.replace(MANIFEST)
    print(f"saved {MANIFEST.relative_to(DATA_DIR.parent).as_posix()}: {len(table)} datasets")


if __name__ == "__main__":
    main()
