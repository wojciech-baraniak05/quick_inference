"""Plik wyników: wszystkie przebiegi w jednym pliku Parquet (opis:
docs/kod/benchmarking/storage.md).

Wiersz na (przebieg, scenariusz, metoda); tylko dane surowe. Metryki liczy analysis/."""
import subprocess
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

# kolumny, które zmieniają się w obrębie przebiegu (date też: metoda może być policzona
# w późniejszym uruchomieniu); pozostałe (dataset, seed, ustawienia) są wspólne dla
# przebiegu i odróżniają go od innych
ARRAY_COLS = ["y_true", "y_pred", "n_used"]     # tablice: jedna wartość na próbkę
ROW_COLS = ["mode", "method", "pi", "delta", "time_s", "date"]
# skąd pochodzi wiersz: plik konfiguracji i wersja kodu (code_version). Nie należą do
# tożsamości przebiegu: ten sam przebieg z innego configu albo commita zastępuje zapisany
PROVENANCE_COLS = ["config", "git_rev"]
# opcjonalne (klasyfikacja, save_proba): rozkład głosów odpytanych drzew
# spłaszczony wierszami (n * l wartości float32, reshape(-1, l)) i kolejność jego kolumn
# (rf.classes_). Tylko do metryk; liczony poza pomiarem czasu. Starsze pliki ich nie mają.
PROBA_COLS = ["y_proba", "proba_classes"]


def run_columns(df: pd.DataFrame) -> list[str]:
    """Kolumny przebiegu (dataset, seed, ustawienia): wszystkie spoza ROW_COLS, ARRAY_COLS,
    PROBA_COLS i PROVENANCE_COLS."""
    other = ROW_COLS + ARRAY_COLS + PROBA_COLS + PROVENANCE_COLS
    return [c for c in df.columns if c not in other]


def code_version(root: str | Path) -> str | None:
    """Skrócony hash commita repozytorium root, z dopiskiem "-dirty", gdy śledzone pliki mają
    niezacommitowane zmiany; None, gdy git jest niedostępny albo root nie jest repozytorium."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    try:
        rev = git("rev-parse", "--short=12", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return None
    return rev + ("-dirty" if dirty else "")


def _warn_new_columns(table: pd.DataFrame, new: pd.DataFrame) -> None:
    """Ostrzeżenie, gdy nowy przebieg ma kolumny przebiegu, których zapisane wiersze nie mają
    (plik ze starszej wersji benchmarku). Brak kolumny liczy się jako None, więc takie
    wiersze nie są zastępowane, tylko zostają obok nowych jako osobne przebiegi."""
    missing = [c for c in run_columns(new) if c not in table.columns or table[c].isna().all()]
    missing = [c for c in missing if new[c].notna().any()]
    if missing:
        warnings.warn(f"results file has {len(table)} rows without run columns {missing} "
                      f"(written by an older benchmark); they count as other runs and stay "
                      f"next to the new rows. Use a new out_file to keep formats apart.",
                      UserWarning, stacklevel=3)


def proba_matrix(row: Mapping[str, Any]) -> NDArray[np.float32] | None:
    """Rozkład głosów wiersza pliku wyników jako macierz (n, l), albo None, gdy go nie ma
    (regresja, save_proba = false, starszy plik; przed 2026-11-28 także scenariusz online)."""
    flat = row.get("y_proba")
    if flat is None or (not isinstance(flat, np.ndarray) and pd.isna(flat)):
        return None
    flat = np.asarray(flat, dtype=np.float32)
    return flat.reshape(-1, len(row["proba_classes"]))


def _row_ids(df: pd.DataFrame, cols: list[str]) -> list[tuple[object, ...]]:
    """Tożsamość każdego wiersza: krotka wartości cols, brak wartości jako None
    (np. kolumna, której starsze przebiegi nie miały)."""
    vals = df.reindex(columns=cols).astype(object)
    vals = vals.where(vals.notna(), None)
    return list(map(tuple, vals.to_numpy()))


def store_runs(path: str | Path, frames: Iterable[pd.DataFrame]) -> Path:
    """Dopisuje przebiegi (Benchmark.to_frame()) do pliku Parquet. Wiersz zastępuje zapisany
    wiersz o tych samych ustawieniach przebiegu (dataset, seed, n_trees...; bez date),
    scenariuszu i metodzie. Pozostałe wiersze zostają, także metody, których nowy przebieg
    nie liczył. Zapis przez plik tymczasowy i podmianę."""
    path = Path(path)
    table = pd.read_parquet(path) if path.exists() else None
    for new in frames:                              # po kolei: późniejszy wygrywa
        if table is not None:
            _warn_new_columns(table, new)
            cols = [*sorted({*run_columns(table), *run_columns(new)}), "mode", "method"]
            replaced = set(_row_ids(new, cols))
            table = table[[row not in replaced for row in _row_ids(table, cols)]]
        table = new if table is None else pd.concat([table, new], ignore_index=True)
    if table is None:
        raise ValueError("store_runs: no runs to store")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    table.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)
    return path
