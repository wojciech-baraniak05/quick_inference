---
tags: [moduł, dane]
źródło: src/data_generate/data_download_real.py
aliases: [data_download_real.py]
---

# data_download_real — `src/data_generate/data_download_real.py`

Pobiera rzeczywiste zbiory z repozytorium UCI (`UCI = https://archive.ics.uci.edu/static/public`)
do `data/real_data/`.

## save
```python
def save(df, target, subdir, name, extra=()) -> None
```
Zapisuje `data/real_data/{subdir}/{name}.parquet` w formacie projektu:
1. Wyjmuje kolumnę celu `target` i kolumny `extra` (nie są cechami).
2. Cechy dostają nazwy `f0, f1, …`; kolumny `extra` wracają pod oryginalną nazwą
   (pomija je `drop_columns` w [[config]]), cel jako `target`.
3. Drukuje liczbę wierszy, cech, dodatkowych kolumn i klas.

## main
```python
def main() -> None
```
- **SUSY** (binarna, 5 mln wierszy) — zip z `SUSY.csv.gz`, cel w kolumnie 0 → `binary/susy`.
- **Statlog Shuttle** (wieloklasowa) — nagłówek w pliku jest uszkodzony, więc
  `skiprows=1`, cel = ostatnia kolumna → `multiclass/shuttle`.
- **Gas Turbine** (regresja) — cel `NOX`, `year` i drugi cel `CO` jako kolumny
  dodatkowe → `regression/gas_turbine`.
