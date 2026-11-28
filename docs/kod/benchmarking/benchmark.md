---
tags: [moduł, benchmarking]
źródło: src/benchmarking/benchmark.py
aliases: [benchmark.py]
---

# benchmark — `src/benchmarking/benchmark.py`

`Benchmark` — metody jednego lasu ([[forest_methods]]) na jednym zbiorze testowym.
Zbiera **surowe** wyniki: predykcje, liczby odpytanych drzew i czasy. Metryk nie liczy
(robi to [[metrics]]).

## Benchmark

### Benchmark — konstruktor
```python
Benchmark(models: ForestMethods, X_test, y_test, metadata=None, n_online=500, n_repeats=1)
```
- `n_online = min(n_online, n_test)`.
- [[#_snapshot_methods]].
- `metadata` z [[testing]] uzupełniana o `task, T, l, n_test, n_online, n_repeats,
  methods, date` (ISO, z dokładnością do sekund).
- Puste słowniki wyników `Y_pred`, `N_used`, `times` (klucz = scenariusz).

### _snapshot_methods
Zapisuje nazwy metod, `pi_levels` (nazwa → `pi`, tylko metody z `pi`) i `deltas`
(nazwa → tolerancja, regresja). Kopia jest potrzebna, bo po [[#release]] las i metody
znikają, a [[#to_frame]] nadal potrzebuje tych danych.

### _n
Liczba próbek scenariusza: `n_test` dla `batch`, `n_online` dla `online`.

### run
```python
def run(modes=SUPPORTED_MODES) -> Self
```
1. Po `release()` → `RuntimeError`.
2. Ponowny [[#_snapshot_methods]] (metody mogły dojść po konstruktorze); `deltas`
   trafiają do metadanych.
3. Dla każdego scenariusza: [[forest_methods#run]] na `X_test[:n]` (z
   `proba=save_proba`), wyniki do słowników, rozkład głosów do `self.proba`.

### release
Ustawia `models` i `X_test` na `None` — zwalnia las (i przez niego dane uczące) oraz
dane testowe. Wyniki zostają; `run()` przestaje działać. Wołane w [[testing]] zaraz po
`run`, żeby nie trzymać w pamięci wielu lasów.

### to_frame
```python
def to_frame() -> pd.DataFrame
```
Wynik w układzie pliku wyników ([[storage]]): wiersz na (scenariusz, metoda).
- Kolumny przebiegu = metadane skalarne (listy i słowniki, np. `methods`, `deltas`, są
  pomijane — ta informacja jest już w wierszach i kolumnach `pi`, `delta`).
- `mode`, `method`, `pi`, `delta`, `time_s`.
- Tablice: `y_true` (pierwsze `n` etykiet), `y_pred`, `n_used`.
- Przy `save_proba` (domyślnie `True`), klasyfikacja, `batch` i `online`: `y_proba` (rozkład głosów
  spłaszczony wierszami, `float32`) i `proba_classes` (`rf.classes_`).

Wołane przez [[suite#add]].
