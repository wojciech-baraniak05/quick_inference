"""Podsumowanie pliku wyników: średnie po seedach (i foldach), sprawdzenie agree_full >= pi i koszt
metod przy tej samej zgodności (tradeoff.py).

Uruchomienie z katalogu głównego:  python -m analysis.summary [plik.parquet] [zgodność ...]
(domyślnie out_file z config.toml i zgodności równe poziomom pi z pliku).
Opis: docs/kod/analysis/summary.md."""
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from analysis.metrics import compute_metrics
from analysis.tradeoff import at_agreement
from benchmark.config import load_config
from benchmark.storage import iter_runs, read_identity, run_columns
from benchmark.paths import DATA_DIR

# kolumny jakości zależą od zadania; summary() pokazuje te, które są w wynikach
SUMMARY_COLS = ["accuracy", "f1", "mae", "rmse", "r2", "agree_rf", "agree_full", "mad_full",
                "ms_per_sample", "speedup_vs_rf", "speedup_vs_full", "trees_mean", "trees_frac"]


# kolumny przebiegu, które zmieniają się między powtórzeniami tych samych ustawień: seed
# i fold to powtórzenia, a liczby próbek różnią się o 1 między foldami walidacji krzyżowej
REPEAT_COLS = ("dataset", "seed", "fold", "n_test", "n_train", "n_online")


def group_columns(raw: pd.DataFrame) -> list[str]:
    """dataset i ustawienia, które zmieniają się w obrębie jakiegoś zbioru (np. dwa max_depth
    w pliku). Przebiegi o różnych ustawieniach nie są więc uśredniane razem; seed i fold są
    powtórzeniami, po których się uśrednia."""
    varying = [c for c in run_columns(raw) if c not in REPEAT_COLS
               and raw.groupby("dataset")[c].nunique(dropna=False).max() > 1]
    return ["dataset", *varying]


def aggregate(m: pd.DataFrame, by: Sequence[str] = ("dataset",), mode: str = "batch",
              stats: str | Sequence[str] = ("mean", "std")) -> pd.DataFrame:
    """Statystyki metryk po seedach, wiersz na (by..., method); by=() uśrednia po wszystkim."""
    df = m[m["mode"] == mode]
    metrics = [c for c in SUMMARY_COLS if c in df.columns]
    stats = stats if isinstance(stats, str) else list(stats)
    return df.groupby([*by, "method"], sort=False, dropna=False)[metrics].agg(stats)


def summary(m: pd.DataFrame, by: Sequence[str] = ("dataset",)) -> None:
    with pd.option_context("display.width", 250, "display.max_columns", None,
                           "display.max_rows", None, "display.float_format", "{:.4f}".format):
        for mode in m["mode"].unique():
            mm = m[m["mode"] == mode]
            n_seeds = mm["seed"].nunique()
            n_folds = mm["fold"].nunique() if "fold" in mm else 1
            runs = f"{n_seeds} seeds" + (f" x {n_folds} folds" if n_folds > 1 else "")
            print(f"\n[{mode}] mean over {runs}, per {', '.join(by)}:")
            print(aggregate(m, by, mode, stats="mean"))
            # ustawienia (np. train_set: las na całej części uczącej albo bez zbioru
            # walidacyjnego) zostają rozdzielone także tu, tylko zbiory danych są uśredniane
            settings = [c for c in by if c != "dataset"]
            print(f"\n[{mode}] mean over all runs"
                  + (f", per {', '.join(settings)}:" if settings else ":"))
            print(aggregate(m, settings, mode, stats="mean"))


def check_pi(m: pd.DataFrame, by: Sequence[str] = ("dataset",)) -> None:
    """Przebiegi, w których zgodność metody z pełnym lasem spadła poniżej jej pi
    (klasyfikacja: ta sama klasa, regresja: różnica w tolerancji delta metody)."""
    if "agree_full" not in m:
        print("agree_full check skipped: no full_voting / full_averaging in the results")
        return
    checked = m[m["pi"].notna() & m["agree_full"].notna()]
    for mode in checked["mode"].unique():
        rows = checked[checked["mode"] == mode]
        counts, failed = [], []
        for name, g in rows.groupby("method", sort=False):
            below = g[g["agree_full"] < g["pi"]]
            counts.append(f"{name} {len(below)}/{len(g)}")
            if len(below):
                failed.append((name, below))
        print(f"[{mode}] runs with agree_full < pi: {', '.join(counts)}")
        for name, below in failed:
            cols = [*by, "seed", *(["fold"] if "fold" in below else []), "pi", "agree_full"]
            print(f"  {name}:\n{below[cols].to_string(index=False)}")


def print_at_agreement(m: pd.DataFrame, targets: Sequence[float],
                       by: Sequence[str] = ("dataset",)) -> None:
    """Koszt rodzin metod (kilka pi albo k) przy zgodnościach targets, w scenariuszu batch."""
    with pd.option_context("display.width", 250, "display.max_columns", None,
                           "display.max_rows", None, "display.float_format", "{:.4f}".format):
        for target in targets:
            t = at_agreement(m, target, by)
            t = t[t["n_points"] > 1]                # krzywa wymaga co najmniej dwóch punktów
            if t.empty:
                print(f"cost at agree_full = {target}: no method family with several pi / k")
                continue
            print(f"\n[batch] cost at agree_full = {target} (interpolated over pi / k):")
            print(t.to_string(index=False))


def main(path: str | Path, targets: Sequence[float] = ()) -> None:
    # plik czytany przebieg po przebiegu: w pamięci jeden przebieg z tablicami naraz
    ids = read_identity(path)
    m = pd.concat([compute_metrics(run) for run in iter_runs(path)], ignore_index=True)
    by = group_columns(ids)
    print(f"{path}: {len(ids)} rows, {ids.groupby(run_columns(ids), dropna=False).ngroups} runs")
    summary(m, by)
    print()
    check_pi(m, by)
    print_at_agreement(m, targets or sorted(m["pi"].dropna().unique()), by)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1], [float(a) for a in sys.argv[2:]])
    else:
        main(DATA_DIR / load_config().out_file)
