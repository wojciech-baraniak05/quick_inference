"""Zapis wielu benchmarków (zbiory danych, powtórzenia) do pliku wyników
(opis: docs/kod/benchmarking/suite.md)."""
from pathlib import Path
from typing import Self

import pandas as pd

from .benchmark import Benchmark
from .storage import store_runs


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
            path = self.parts_dir / f"{n:06d}.parquet"
            tmp = path.with_suffix(".tmp")
            self._unsaved[0].to_parquet(tmp, index=False, compression="zstd")
            tmp.replace(path)
            self._unsaved.pop(0)

    def save(self) -> Path:
        """Scala części (i przebiegi, których części nie zapisano) z plikiem wyników jednym
        zapisem, potem usuwa części. Gdy zapis się nie uda (np. plik otwarty w innym
        programie), części zostają i są scalane przy następnym save() albo uruchomieniu."""
        self._write_parts()
        parts = self.parts()
        if parts:
            store_runs(self.out_file, (pd.read_parquet(p) for p in parts))
            for p in parts:
                p.unlink()
        if self.parts_dir.is_dir() and not any(self.parts_dir.iterdir()):
            self.parts_dir.rmdir()
        return self.out_file

    def __len__(self) -> int:
        return self.n_runs
