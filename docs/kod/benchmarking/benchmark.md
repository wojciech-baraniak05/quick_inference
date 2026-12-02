---
tags: [moduł, benchmarking]
źródło: src/benchmarking/benchmark.py
aliases: [benchmark.py]
---

# benchmark — `src/benchmarking/benchmark.py`

`Benchmark` — metody jednego lasu ([[forest_methods]]) na jednym zbiorze testowym.
Zbiera **surowe** wyniki: predykcje, liczby odpytanych drzew i czasy. Metryk nie liczy
(robi to [[metrics]]).

## run_settings
```python
def run_settings(task, T, l, n_test, n_online, n_repeats) -> dict
```
Ustawienia przebiegu, które `Benchmark` dopisuje do metadanych: `task, T, l, n_test,
n_online = min(n_online, n_test), n_repeats`. Osobna funkcja, bo [[testing]] z `--resume`
składa z niej tożsamość przebiegu **przed** treningiem lasu ([[storage#StoredRuns]]); obie
strony korzystają z tego samego kodu, więc nie mogą się rozjechać.

## Benchmark

### Benchmark — konstruktor
```python
Benchmark(models: ForestMethods, X_test, y_test, metadata=None, n_online=500, n_repeats=1,
          save_proba=True, test_idx=None)
```
- `n_online = min(n_online, n_test)`.
- `test_idx` — indeksy wierszy zbioru, z których pochodzi `X_test` (w tej samej
  kolejności; [[data#make_splits]]); zapisywane jako `int32`, długość musi się zgadzać
  z `y_test` (inaczej `ValueError`). `None` — kolumny `test_idx` nie ma.
- [[#_snapshot_methods]].
- `metadata` z [[testing]] uzupełniana o [[#run_settings]] (`task, T, l, n_test,
  n_online, n_repeats`), `methods` i `date` (ISO, z dokładnością do sekund).
- `save_proba` — czy `run` liczy też rozkład głosów (klasyfikacja, poza pomiarem czasu,
  [[forest_methods#run]]).
- Puste słowniki wyników `Y_pred`, `N_used`, `times`, `proba` (klucz = scenariusz).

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
- `mode`, `method`, `method_type` ([[registry#method_type]]), `params`
  ([[base#method_params / params_json]]), `pi`, `delta`, `time_s`.
- Tablice: `y_true` (pierwsze `n` etykiet), `y_pred`, `n_used`, oraz `test_idx`
  (pierwsze `n` indeksów, gdy podano), więc `y_true == y[test_idx]` w obu scenariuszach.
- Przy `save_proba` (domyślnie `True`), klasyfikacja, `batch` i `online`: `y_proba` (rozkład głosów
  spłaszczony wierszami, `float32`) i `proba_classes` (`rf.classes_`).

Wołane przez [[suite#add]].

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### Benchmark — jeden las, jeden zbiór testowy

Benchmark nie liczy metryk: zbiera dane surowe, które idą do pliku wyników ([[storage#Plik wyników|storage: Plik wyników]]).
Metryki liczy z pliku `analysis/` ([[metrics#Analiza — metryki z pliku wyników|metrics: Analiza — metryki z pliku wyników]]).

- Tryb `batch` używa całego `X_test`, tryb `online` pierwszych `n_online` próbek.
- `Benchmark` trzyma własne kopie tego, czego potrzebuje zapis: `names`, `T`, `classes`,
  `pi_levels` (nazwa metody → `pi`), `deltas` (nazwa metody → `delta`). Są odświeżane na
  początku `run()`, bo metody mogły dojść po utworzeniu benchmarku.
- `release()` zwalnia las, dane uczące i `X_test`. `to_frame()` działa dalej, `run()`
  zgłasza błąd.
- `to_frame()` daje surowe wyniki w układzie pliku wyników: wiersz na (scenariusz, metoda),
  skalarne metadane jako kolumny, `method_type`, `params`, `pi` i `delta` metody, `time_s` i tablice `y_true`,
  `y_pred`, `n_used`. Listy i słowniki metadanych (`methods`, `deltas`) są pomijane, bo
  opisują je wiersze i kolumny `pi`, `delta`.

### Regresja w benchmarku

`ForestMethods` rozpoznaje zadanie po typie lasu (`task`). Dla `RandomForestRegressor`
`classes` jest pustą tablicą, `l = 0`, a `Y_pred` ma typ `float64`. `delta` metody (po
`fit`) trafia do kolumny `delta` pliku wyników. Jest potrzebne, bo `delta_std` daje
w każdym przebiegu inną tolerancję. Metryki regresji: [[metrics#method_metrics]].
