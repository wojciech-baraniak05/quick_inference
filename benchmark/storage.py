"""Plik wyników: wszystkie przebiegi w jednym pliku Parquet (opis:
docs/kod/benchmark/storage.md).

Wiersz na (przebieg, scenariusz, metoda); tylko dane surowe. Metryki liczy analysis/.
Moduł definiuje format (grupy i kolejność kolumn, wersja), zapisuje go (BenchmarkSuite:
części po każdym przebiegu; store_runs: strumieniowe scalanie z plikiem) i czyta
(read_results, iter_runs, read_identity, StoredRuns, proba_matrix)."""
import subprocess
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from .measure import Benchmark

# ------------------------------------------------------------------------------------------
# format: grupy kolumn w kolejności zapisu
# ------------------------------------------------------------------------------------------
# tożsamość przebiegu: zbiór, podział, las, pomiar. Wiersze o tych samych wartościach tych
# kolumn (oraz mode i method) zastępują się przy zapisie. Lista ustala tylko kolejność:
# kolumną przebiegu jest każda kolumna spoza pozostałych grup (run_columns), więc starsze
# pliki z innymi kolumnami grupują się poprawnie
RUN_COLS = ["dataset", "dataset_path", "task", "seed", "folds", "fold", "stratified",
            "test_size", "val_size", "train_set", "drop_columns", "T", "max_depth",
            "class_weight", "l",
            "n_train", "n_test", "n_online", "n_repeats", "sklearn_soft_voting"]
# metoda: scenariusz, nazwa (tożsamość wiersza) i opis. method_type i params: typ metody
# (klucz rejestru) i wszystkie argumenty jej konstruktora jako JSON (base.params_json)
METHOD_COLS = ["mode", "method", "method_type", "params", "pi", "delta"]
TIME_COLS = ["time_s"]                          # mediana z n_repeats pomiarów
ARRAY_COLS = ["y_true", "y_pred", "n_used"]     # tablice: jedna wartość na próbkę
# opcjonalne: indeksy próbek testowych w pliku zbioru (wiersze po wczytaniu), w kolejności
# y_true. Pozwalają sparować predykcje tej samej próbki między przebiegami i sprawdzić, że
# przy walidacji krzyżowej każda próbka jest testowana raz na seed
INDEX_COLS = ["test_idx"]
# opcjonalne (klasyfikacja, save_proba): rozkład głosów odpytanych drzew spłaszczony
# wierszami (n * l wartości float32, reshape(-1, l)) i kolejność jego kolumn (rf.classes_)
PROBA_COLS = ["y_proba", "proba_classes"]
# skąd pochodzi wiersz: plik konfiguracji, wersja kodu (code_version) i koniec pomiaru. Nie
# należą do tożsamości: ten sam przebieg z innego configu, commita albo dnia zastępuje zapisany
PROVENANCE_COLS = ["config", "git_rev", "finished_at"]
COLUMNS = [*RUN_COLS, *METHOD_COLS, *TIME_COLS, *ARRAY_COLS, *INDEX_COLS, *PROBA_COLS,
           *PROVENANCE_COLS]
_NOT_RUN = {*METHOD_COLS, *TIME_COLS, *ARRAY_COLS, *INDEX_COLS, *PROBA_COLS, *PROVENANCE_COLS}

# wersja formatu w metadanych pliku Parquet; brak klucza = format 1 (przed 2026-12-03)
FORMAT_VERSION = 2
FORMAT_KEY = b"qi_format"
# nazwy formatu 1 -> obecne (read_results)
LEGACY_NAMES = {"forest_data": "train_set", "date": "finished_at"}


def is_run_column(name: str) -> bool:
    """Czy kolumna należy do tożsamości przebiegu (spoza METHOD_COLS, TIME_COLS, tablic
    i PROVENANCE_COLS)."""
    return name not in _NOT_RUN


def run_columns(df: pd.DataFrame) -> list[str]:
    """Kolumny przebiegu (dataset, seed, fold, ustawienia) obecne w df."""
    return [c for c in df.columns if is_run_column(c)]


def order_columns(df: pd.DataFrame) -> pd.DataFrame:
    """df z kolumnami w kolejności COLUMNS; nieznane kolumny na końcu."""
    known = [c for c in COLUMNS if c in df.columns]
    return df[known + [c for c in df.columns if c not in COLUMNS]]


# ------------------------------------------------------------------------------------------
# wersja formatu
# ------------------------------------------------------------------------------------------
def file_format(path: str | Path) -> int:
    """Wersja formatu pliku Parquet z jego metadanych (1, gdy klucza nie ma)."""
    meta = pq.read_schema(path).metadata or {}
    return int(meta.get(FORMAT_KEY, b"1"))


def check_format(path: str | Path) -> None:
    """ValueError, gdy plik ma inny format niż ten, który zapisuje benchmark. Do takiego pliku
    nie dopisujemy: zastępowanie wierszy porównuje kolumny przebiegu, a te różnią się między
    formatami, więc stare wiersze nie zostałyby zastąpione, tylko leżały obok nowych."""
    version = file_format(path)
    if version != FORMAT_VERSION:
        raise ValueError(f"results file {path} has format {version}, this benchmark writes "
                         f"format {FORMAT_VERSION}: use a new out_file (analysis reads both)")


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Zapis z kolumnami w kolejności COLUMNS i wersją formatu, przez plik tymczasowy
    i podmianę (przerwany zapis nie psuje pliku)."""
    table = pa.Table.from_pandas(order_columns(df), preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                           FORMAT_KEY: str(FORMAT_VERSION).encode()})
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)


# ------------------------------------------------------------------------------------------
# odczyt
# ------------------------------------------------------------------------------------------
def read_results(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    """Plik wyników dowolnego formatu (pd.read_parquet z kwargs) z nazwami kolumn formatu
    FORMAT_VERSION (LEGACY_NAMES). Dla analizy; benchmark do starszych plików nie dopisuje."""
    return pd.read_parquet(path, **kwargs).rename(columns=LEGACY_NAMES)


def proba_matrix(row: Mapping[str, Any]) -> NDArray[np.float32] | None:
    """Rozkład głosów wiersza pliku wyników jako macierz (n, l), albo None, gdy go nie ma
    (regresja, save_proba = false, starszy plik; przed 2026-11-28 także scenariusz online)."""
    flat = row.get("y_proba")
    if flat is None or (not isinstance(flat, np.ndarray) and pd.isna(flat)):
        return None
    flat = np.asarray(flat, dtype=np.float32)
    return flat.reshape(-1, len(row["proba_classes"]))


def _row_ids(df: pd.DataFrame, cols: list[str]) -> list[tuple[object, ...]]:
    """Tożsamość każdego wiersza: krotka wartości cols, brak wartości jako None (NaN != NaN
    nie psuje porównania; brakująca kolumna też liczy się jako None)."""
    vals = df.reindex(columns=cols).astype(object)
    vals = vals.where(vals.notna(), None)
    return list(map(tuple, vals.to_numpy()))


class StoredRuns:
    """Tożsamości wierszy zapisanych w pliku wyników (bez kolumn tablicowych, więc odczyt jest
    szybki nawet dla dużego pliku): has() mówi, czy wiersz o danych ustawieniach przebiegu,
    scenariuszu i metodzie już jest, czyli czy store_runs by go zastąpił. Do pomijania
    policzonych metod (--resume)."""

    def __init__(self, path: str | Path) -> None:
        path = Path(path)
        self.table = pd.DataFrame(columns=["mode", "method"])
        if path.exists():
            check_format(path)
            cols = [c for c in pq.read_schema(path).names if is_run_column(c)]
            self.table = pd.read_parquet(path, columns=[*cols, "mode", "method"])
        self._ids: dict[tuple[str, ...], set[tuple[object, ...]]] = {}

    def __len__(self) -> int:
        return len(self.table)

    def has(self, run: Mapping[str, Any], mode: str, method: str) -> bool:
        """run: metadane przebiegu (jak Benchmark.metadata; kolumny spoza przebiegu, np.
        config i git_rev, są pomijane)."""
        run = {k: v for k, v in run.items() if is_run_column(k)}
        cols = tuple(sorted({*run_columns(self.table), *run}))
        if cols not in self._ids:
            self._ids[cols] = set(_row_ids(self.table, [*cols, "mode", "method"]))
        row = pd.DataFrame([{**run, "mode": mode, "method": method}])
        return _row_ids(row, [*cols, "mode", "method"])[0] in self._ids[cols]


# ------------------------------------------------------------------------------------------
# zapis
# ------------------------------------------------------------------------------------------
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


class _Source:
    """Źródło scalania: plik Parquet (czytany grupa wierszy po grupie) albo ramka w pamięci.
    ids: kolumny tożsamości wszystkich wierszy (bez tablic, więc tanio)."""

    def __init__(self, item: pd.DataFrame | str | Path) -> None:
        self.file: pq.ParquetFile | None = None
        if isinstance(item, (str, Path)):
            self.file = pq.ParquetFile(item)
            self.schema = self.file.schema_arrow
            cols = [c for c in self.schema.names if is_run_column(c)] + ["mode", "method"]
            self.ids = self.file.read(columns=cols).to_pandas()
            sizes = [self.file.metadata.row_group(i).num_rows
                     for i in range(self.file.num_row_groups)]
        else:
            self.table = pa.Table.from_pandas(order_columns(item), preserve_index=False)
            self.schema = self.table.schema
            self.ids = item.reset_index(drop=True)
            sizes = [len(item)]
        self.starts = np.cumsum([0, *sizes])
        self._cached: tuple[int, pa.Table] | None = None

    def _row_group(self, i: int) -> pa.Table:
        if self.file is None:
            return self.table
        if self._cached is None or self._cached[0] != i:
            self._cached = (i, self.file.read_row_group(i))
        return self._cached[1]

    def take(self, rows: list[int]) -> list[pa.Table]:
        """Wiersze rows (rosnąco) jako tabele, po jednej na grupę wierszy pliku."""
        rows_arr = np.asarray(rows)
        groups = np.searchsorted(self.starts, rows_arr, side="right") - 1
        return [self._row_group(int(g)).take(rows_arr[groups == g] - self.starts[g])
                for g in np.unique(groups)]

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None


def _target_schema(schemas: list[pa.Schema]) -> pa.Schema:
    """Wspólny schemat źródeł (kolumna null w jednym, double w drugim -> double; brakująca
    kolumna -> pusta), kolumny w kolejności COLUMNS, z wersją formatu, bez metadanych pandas
    (kolumny różnią się między źródłami)."""
    schema = pa.unify_schemas([s.remove_metadata() for s in schemas],
                              promote_options="permissive")
    names = [c for c in COLUMNS if c in schema.names]
    names += [c for c in schema.names if c not in COLUMNS]
    return pa.schema([schema.field(c) for c in names],
                     metadata={FORMAT_KEY: str(FORMAT_VERSION).encode()})


def _conform(table: pa.Table, schema: pa.Schema) -> pa.Table:
    cols = [table.column(f.name) if f.name in table.column_names
            else pa.nulls(len(table), f.type) for f in schema]
    return pa.Table.from_arrays(cols, names=schema.names).cast(schema)


def store_runs(path: str | Path, frames: Iterable[pd.DataFrame | str | Path]) -> Path:
    """Dopisuje przebiegi do pliku Parquet: ramki (Benchmark.to_frame()) albo pliki części.
    Wiersz zastępuje zapisany wiersz o tych samych kolumnach przebiegu, scenariuszu i metodzie;
    z kilku nowych źródeł o tej samej tożsamości wygrywa późniejsze. Pozostałe wiersze zostają,
    także metody, których nowy przebieg nie liczył. Plik innego formatu -> ValueError
    (check_format).

    Zapis strumieniowy: tożsamości czytane są bez tablic, a wiersze przepisywane przebieg po
    przebiegu (każdy przebieg = jedna grupa wierszy Parquet, także gdy jego metody pochodzą
    z kilku źródeł, np. po --resume), więc pamięć nie rośnie z rozmiarem pliku. Taki układ
    pozwala iter_runs czytać plik przebieg po przebiegu."""
    path = Path(path)
    items = list(frames)
    if not items:
        raise ValueError("store_runs: no runs to store")
    if path.exists():
        check_format(path)
        items = [path, *items]
    sources = [_Source(item) for item in items]
    try:
        cols = sorted({c for s in sources for c in run_columns(s.ids)})
        n_run = len(cols)
        cols += ["mode", "method"]
        # od końca: wiersz zostaje, jeśli żadne późniejsze źródło nie ma wiersza o tej tożsamości
        seen: set[tuple[object, ...]] = set()
        kept: list[list[tuple[object, ...] | None]] = []
        for s in reversed(sources):
            ids = _row_ids(s.ids, cols)
            kept.append([None if row in seen else row for row in ids])
            seen.update(ids)
        kept.reverse()
        # przebieg -> [(źródło, wiersze)] w kolejności pierwszego wystąpienia
        runs: dict[tuple[object, ...], dict[int, list[int]]] = {}
        for si, rows in enumerate(kept):
            for ri, row in enumerate(rows):
                if row is not None:
                    runs.setdefault(row[:n_run], {}).setdefault(si, []).append(ri)
        schema = _target_schema([s.schema for s in sources])
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
            for pieces in runs.values():
                tables = [_conform(t, schema) for si, rows in pieces.items()
                          for t in sources[si].take(rows)]
                writer.write_table(pa.concat_tables(tables), row_group_size=1 << 30)
    finally:
        for s in sources:
            s.close()
    tmp.replace(path)
    return path


def iter_runs(path: str | Path, columns: Sequence[str] | None = None) -> Iterator[pd.DataFrame]:
    """Plik wyników przebieg po przebiegu (ramka na przebieg, nazwy kolumn jak w
    read_results), bez wczytywania całego pliku. columns: kolumny do wczytania (kolumny
    przebiegu dochodzą zawsze). Plik zapisany przez store_runs ma przebieg w jednej grupie
    wierszy; w starszym układzie czytane są razem grupy, które dzielą jakiś przebieg (plik
    z jedną grupą wierszy - w całości)."""
    pf = pq.ParquetFile(path)
    try:
        names = pf.schema_arrow.names
        # tożsamość według nazw po LEGACY_NAMES (w formacie 1 "date" to pochodzenie, nie przebieg)
        run_cols = [c for c in names if is_run_column(LEGACY_NAMES.get(c, c))]
        if columns is not None:
            columns = [*run_cols, *[c for c in columns if c in names and c not in run_cols]]
        ids = _row_ids(pf.read(columns=run_cols).to_pandas(), run_cols)
        last = {rid: i for i, rid in enumerate(ids)}            # ostatni wiersz przebiegu
        starts = np.cumsum([0, *(pf.metadata.row_group(i).num_rows
                                 for i in range(pf.num_row_groups))])
        first, need = 0, -1
        for g in range(pf.num_row_groups):
            lo, hi = int(starts[g]), int(starts[g + 1])
            need = max([need, *(last[rid] for rid in ids[lo:hi])])
            if need >= hi:                      # przebieg ciągnie się do następnych grup
                continue
            df = (pf.read_row_groups(range(first, g + 1), columns=columns).to_pandas()
                  .rename(columns=LEGACY_NAMES))
            positions: dict[tuple[object, ...], list[int]] = {}
            for pos, rid in enumerate(ids[int(starts[first]):hi]):
                positions.setdefault(rid, []).append(pos)
            for pos in positions.values():
                yield df.iloc[pos].reset_index(drop=True)
            first = g + 1
    finally:
        pf.close()


def read_identity(path: str | Path, extra: Sequence[str] = ()) -> pd.DataFrame:
    """Kolumny przebiegu, mode, method i extra (bez tablic, więc tanio) całego pliku, z nazwami
    jak w read_results."""
    names = pq.read_schema(path).names
    cols = [c for c in names
            if is_run_column(LEGACY_NAMES.get(c, c)) or c in ("mode", "method", *extra)]
    return pd.read_parquet(path, columns=cols).rename(columns=LEGACY_NAMES)


class BenchmarkSuite:
    """Zapisuje każdy dodany benchmark od razu po policzeniu jako mały plik części obok pliku
    wyników (<out_file>.parts/), a save() scala części z plikiem wyników jednym zapisem.
    Plik wyników (nawet setki MB) nie jest więc czytany i przepisywany po każdym przebiegu.
    Części po przerwanym przebiegu są scalane przy następnym utworzeniu BenchmarkSuite dla
    tego pliku. Wyników nie trzyma: metryki liczy analysis/."""

    def __init__(self, out_file: str | Path) -> None:
        self.out_file = Path(out_file)
        self.parts_dir = self.out_file.with_name(self.out_file.name + ".parts")
        self.n_runs = 0
        self._unsaved: list[pd.DataFrame] = []      # przebiegi, których części nie zapisano
        # inny format wychodzi teraz, a nie dopiero przy scalaniu po całym benchmarku
        for path in [self.out_file, *self.parts()]:
            if path.exists():
                check_format(path)
        leftover = self.parts()
        if leftover:
            print(f"merging {len(leftover)} runs left by an interrupted benchmark "
                  f"into {self.out_file}")
            self.save()

    def parts(self) -> list[Path]:
        """Zapisane, jeszcze nie scalone części, w kolejności dodania."""
        return sorted(self.parts_dir.glob("*.parquet"))

    def add(self, b: Benchmark) -> Self:
        """Zapisuje przebieg jako część. Błąd zapisu nie przerywa benchmarku: przebieg czeka
        w pamięci i jest zapisywany przy następnym add() albo w save()."""
        self._unsaved.append(b.to_frame())
        self.n_runs += 1
        try:
            self._write_parts()
        except OSError as e:
            print(f"  run not written ({e}); retried on next add()/save()")
        return self

    def _write_parts(self) -> None:
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        while self._unsaved:
            existing = self.parts()
            # numer po ostatniej części (także po przerwanym przebiegu): kolejność = kolejność
            # dodania, więc przy scalaniu późniejszy przebieg wygrywa
            n = int(existing[-1].stem) + 1 if existing else 0
            _write_parquet(self._unsaved[0], self.parts_dir / f"{n:06d}.parquet")
            self._unsaved.pop(0)

    def save(self) -> Path:
        """Scala części (i przebiegi, których części nie zapisano) z plikiem wyników jednym
        zapisem, potem usuwa części. Gdy zapis się nie uda (np. plik otwarty w innym
        programie), części zostają i są scalane przy następnym save() albo uruchomieniu."""
        self._write_parts()
        parts = self.parts()
        if parts:
            store_runs(self.out_file, parts)
            for p in parts:
                p.unlink()
        if self.parts_dir.is_dir() and not any(self.parts_dir.iterdir()):
            self.parts_dir.rmdir()
        return self.out_file

    def __len__(self) -> int:
        return self.n_runs
