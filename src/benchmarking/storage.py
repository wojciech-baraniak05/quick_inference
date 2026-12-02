"""Plik wyników: wszystkie przebiegi w jednym pliku Parquet (opis:
docs/kod/benchmarking/storage.md).

Wiersz na (przebieg, scenariusz, metoda); tylko dane surowe. Metryki liczy analysis/."""
import json
import subprocess
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numpy.typing import NDArray

# kolumny, które zmieniają się w obrębie przebiegu (date też: metoda może być policzona
# w późniejszym uruchomieniu); pozostałe (dataset, seed, ustawienia) są wspólne dla
# przebiegu i odróżniają go od innych
ARRAY_COLS = ["y_true", "y_pred", "n_used"]     # tablice: jedna wartość na próbkę
# method_type i params: typ metody (klucz rejestru) i wszystkie argumenty jej konstruktora
# jako JSON (methods.base.params_json); opisują metodę, ale tożsamością wiersza zostaje method
ROW_COLS = ["mode", "method", "method_type", "params", "pi", "delta", "time_s", "date"]
# skąd pochodzi wiersz: plik konfiguracji i wersja kodu (code_version). Nie należą do
# tożsamości przebiegu: ten sam przebieg z innego configu albo commita zastępuje zapisany
PROVENANCE_COLS = ["config", "git_rev"]
# opcjonalne (klasyfikacja, save_proba): rozkład głosów odpytanych drzew
# spłaszczony wierszami (n * l wartości float32, reshape(-1, l)) i kolejność jego kolumn
# (rf.classes_). Tylko do metryk; liczony poza pomiarem czasu. Starsze pliki ich nie mają.
PROBA_COLS = ["y_proba", "proba_classes"]
# opcjonalne: indeksy próbek testowych w pliku zbioru (wiersze po wczytaniu), w kolejności
# y_true. Pozwalają sparować predykcje tej samej próbki między przebiegami i sprawdzić, że
# przy walidacji krzyżowej każda próbka jest testowana raz na seed. Starsze pliki ich nie mają
INDEX_COLS = ["test_idx"]
# kolumny, które nie są kolumnami przebiegu (zmieniają się w jego obrębie albo opisują pochodzenie)
_NOT_RUN = ROW_COLS + ARRAY_COLS + PROBA_COLS + INDEX_COLS + PROVENANCE_COLS


def run_columns(df: pd.DataFrame) -> list[str]:
    """Kolumny przebiegu (dataset, seed, fold, ustawienia): wszystkie spoza ROW_COLS,
    ARRAY_COLS, PROBA_COLS, INDEX_COLS i PROVENANCE_COLS."""
    return [c for c in df.columns if c not in _NOT_RUN]


def _is_run_value(key: str, value: object) -> bool:
    """Czy pozycja metadanych przebiegu trafia do pliku jako kolumna przebiegu: listy
    i słowniki nie trafiają (Benchmark.to_frame), a kolumny ROW_COLS i inne nie są
    kolumnami przebiegu (run_columns)."""
    return key not in _NOT_RUN and not isinstance(value, (list, dict))


class StoredRuns:
    """Tożsamości wierszy zapisanych w pliku wyników (bez kolumn tablicowych, więc odczyt jest
    szybki nawet dla dużego pliku): has() mówi, czy wiersz o danych ustawieniach przebiegu,
    scenariuszu i metodzie już jest, czyli czy store_runs by go zastąpił. Do pomijania
    policzonych metod (testing.py --resume)."""

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        self.table = pd.DataFrame(columns=["mode", "method"])
        if path.exists():
            names = pq.read_schema(path).names
            cols = [c for c in names if _is_run_value(c, None)] + ["mode", "method"]
            self.table = pd.read_parquet(path, columns=cols)
        self._ids: dict[tuple[str, ...], set[tuple[object, ...]]] = {}

    def __len__(self) -> int:
        return len(self.table)

    def has(self, run: Mapping[str, Any], mode: str, method: str) -> bool:
        """run: metadane przebiegu (jak Benchmark.metadata; listy, słowniki i kolumny spoza
        przebiegu, np. config i git_rev, są pomijane). Brak kolumny liczy się jako None, jak
        w store_runs."""
        run = {k: v for k, v in run.items() if _is_run_value(k, v)}
        cols = tuple(sorted({*run_columns(self.table), *run}))
        if cols not in self._ids:
            self._ids[cols] = set(_row_ids(self.table, [*cols, "mode", "method"]))
        row = pd.DataFrame([{**run, "mode": mode, "method": method}])
        return _row_ids(row, [*cols, "mode", "method"])[0] in self._ids[cols]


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


def parse_params(value: object) -> dict[str, Any]:
    """Wartość kolumny params jako słownik; brak (starszy plik, metoda bez zapisu) -> {}."""
    if isinstance(value, str) and value:
        return json.loads(value)
    return {}


def expand_params(df: pd.DataFrame, prefix: str = "p_") -> pd.DataFrame:
    """df z dopisanymi kolumnami prefix + parametr dla każdego parametru z kolumny params
    (np. p_order, p_n_prior); wiersze bez danego parametru mają w jego kolumnie brak.
    Bez kolumny params zwraca kopię df bez zmian."""
    out = df.copy()
    if "params" not in df.columns:
        return out
    flat = pd.json_normalize([parse_params(v) for v in df["params"]], max_level=0)
    flat.index = df.index
    for col in flat.columns:
        out[prefix + col] = flat[col]
    return out


def _row_ids(df: pd.DataFrame, cols: list[str]) -> list[tuple[object, ...]]:
    """Tożsamość każdego wiersza: krotka wartości cols, brak wartości jako None
    (np. kolumna, której starsze przebiegi nie miały)."""
    vals = df.reindex(columns=cols).astype(object)
    vals = vals.where(vals.notna(), None)
    return list(map(tuple, vals.to_numpy()))


def store_runs(path: str | Path, frames: Iterable[pd.DataFrame]) -> Path:
    """Dopisuje przebiegi (Benchmark.to_frame()) do pliku Parquet. Wiersz zastępuje zapisany
    wiersz o tych samych ustawieniach przebiegu (dataset, seed, n_trees...; bez date),
    scenariuszu i metodzie; z kilku nowych ramek o tej samej tożsamości wygrywa późniejsza.
    Pozostałe wiersze zostają, także metody, których nowy przebieg nie liczył. Plik jest
    czytany i zapisywany raz, niezależnie od liczby ramek; zapis przez plik tymczasowy
    i podmianę."""
    path = Path(path)
    new = list(frames)
    if not new:
        raise ValueError("store_runs: no runs to store")
    table = pd.read_parquet(path) if path.exists() else None
    if table is not None:
        for frame in new:
            _warn_new_columns(table, frame)
    parts = ([table] if table is not None else []) + new
    # brak kolumny w ramce liczy się jako None, więc suma kolumn wszystkich ramek nie zmienia
    # porównania dwóch ramek, które którejś z tych kolumn nie mają
    cols = [*sorted({c for f in parts for c in run_columns(f)}), "mode", "method"]
    # od końca: wiersz zostaje, jeśli żadna późniejsza ramka nie ma wiersza o tej tożsamości
    # (to samo, co zastępowanie ramka po ramce, ale bez kopiowania tabeli przy każdej ramce)
    seen: set[tuple[object, ...]] = set()
    kept: list[pd.DataFrame] = []
    for frame in reversed(parts):
        ids = _row_ids(frame, cols)
        kept.append(frame[[row not in seen for row in ids]])
        seen.update(ids)
    # ramki w całości zastąpione pomijamy (pandas ostrzega przy łączeniu pustych ramek)
    out = pd.concat([f for f in kept[::-1] if len(f)] or kept[:1], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    out.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)
    return path
