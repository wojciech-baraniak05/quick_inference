---
tags: [moduł, benchmarking, zapis]
źródło: src/benchmarking/suite.py
aliases: [suite.py, BenchmarkSuite]
---

# suite — `src/benchmarking/suite.py`

`BenchmarkSuite` dopisuje każdy benchmark do pliku wyników **od razu po policzeniu**
(przerwany benchmark nie traci gotowych przebiegów). Wyników nie trzyma w pamięci.

## BenchmarkSuite

### BenchmarkSuite — konstruktor
```python
BenchmarkSuite(out_file)
```
`out_file` jako `Path`, licznik `n_runs = 0`, lista `_unsaved` przebiegów czekających na
zapis.

### add
```python
def add(b: Benchmark) -> Self
```
1. [[benchmark#to_frame]] → do `_unsaved`, `n_runs += 1`.
2. [[#save]]. `OSError` (np. plik otwarty w innym programie) **nie przerywa**
   benchmarku: komunikat, a przebieg czeka do następnego `add()` albo `save()`.

### save
```python
def save() -> Path
```
Jeśli są zaległe przebiegi: [[storage#store_runs]] i wyczyszczenie listy. Zwraca ścieżkę
pliku.

### `__len__`
Liczba dodanych przebiegów (`n_runs`).

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### BenchmarkSuite — zapis wielu przebiegów

- `BenchmarkSuite(out_file)`: każde `add()` od razu dopisuje przebieg do pliku Parquet
  (`store_runs`). Wyników nie trzyma w pamięci, tylko licznik (`len(suite)`).
- Błąd zapisu (np. plik zablokowany przez inny program) nie przerywa benchmarku: ramka
  przebiegu czeka w `_unsaved` i jest dopisywana przy następnym `add()` albo w `save()`.
- Nie ma wznawiania: ponowne uruchomienie liczy wszystko od początku.
