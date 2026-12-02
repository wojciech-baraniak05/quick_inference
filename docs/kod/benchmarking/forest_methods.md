---
tags: [moduł, benchmarking]
źródło: src/benchmarking/forest_methods.py
aliases: [forest_methods.py, ForestMethods]
---

# forest_methods — `src/benchmarking/forest_methods.py`

`ForestMethods` — zbiór metod inferencji dopasowanych do **jednego** wytrenowanego lasu;
uruchamia je i mierzy czas. `RunResult = (Y_pred, N_used, times)`, wiersz = metoda.

## ForestMethods

### ForestMethods — konstruktor
```python
ForestMethods(rf, methods=None, X_train=None, y_train=None, X_val=None, y_val=None)
```
- Zapamiętuje las i dane przekazywane do `fit` każdej metody.
- `task` wykrywany z typu lasu; `classes` (pusta tablica w regresji), `T`, `l`.
- `methods=None` → domyślne odniesienia: `[SklearnRF(), FullVoting()]` albo
  `[SklearnRFReg(), FullAveraging()]`. [[testing]] podaje `methods=[]` i dodaje metody
  po jednej, żeby błąd jednej nie przerywał reszty.
- Każda metoda przez [[#add_method]].

### names
Właściwość: lista nazw metod w kolejności dodania.

### add_method
```python
def add_method(method) -> Self
```
Odrzuca powtórzoną nazwę, wywołuje
`method.fit(rf, X_train, y_train, X_val, y_val)` i dopisuje metodę. Wyjątki z `fit`
przechodzą wyżej (w [[testing]] metoda jest wtedy pomijana). Czas `fit` trafia do
`fit_times[nazwa]` (tylko do logu [[testing]], nie do pliku wyników).

### index
Pozycja metody o danej nazwie.

### _run_method
```python
def _run_method(method, X, mode) -> (y, n_used, votes)
```
Klasyfikacja: `batch` → [[base#predict_votes_batch]], `online` →
[[base#predict_votes_one]] dla każdego wiersza i złożenie wyników w tablice (głosy:
`np.stack`). Regresja: `predict_batch` / `predict_one`, `votes = None`.

### run
```python
def run(X, mode="batch", n_repeats=1, proba=False) -> RunResult
```
1. [[modes#check_modes]].
2. Macierze `Y (metody × próbki)` w typie `classes` (w regresji `float64`), `N`, wektor
   `times`.
3. Każda metoda jest uruchamiana `n_repeats` razy ([[#_run_method]]), czas
   `perf_counter`; zapisywana jest **mediana** czasów (odporna na zakłócenia),
   a predykcje i głosy z ostatniego powtórzenia. Metody z kolejnością drzew
   ([[base#TreeOrder]]) przed każdym powtórzeniem, poza pomiarem, dostają
   [[base#reset_rng]]: wszystkie powtórzenia i scenariusze losują te same permutacje co
   pierwsza predykcja po `fit`, więc przy `order = "random"` wynik nie zależy od
   `n_repeats` ani od listy scenariuszy, a powtórzenia mierzą tę samą pracę.
4. Wyniki zapisywane też w `self.Y_pred[mode]`, `N_used[mode]`, `times[mode]`.
5. `proba=True` (klasyfikacja): **po** pomiarach, poza mierzonym czasem, rozkład głosów
   z głosów ostatniego pomiaru ([[base#proba_from_votes]]) → `self.proba[mode]`
   (metody × próbki × klasy, `float32`). Nie ma drugiego przebiegu: rozkład dotyczy tych
   samych drzew co zapisane predykcje, także przy `order = "random"`, a stan generatora
   po przebiegu jest taki sam jak bez `proba`. Zgodność argmax z `y_pred` jest sprawdzana
   (`RuntimeError`).

Wywoływana z [[benchmark#run]].

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### ForestMethods — metody jednego lasu

Po `run(X, mode)` wyniki są w macierzach, w których wiersz `i` odpowiada metodzie
`names[i]`:

```
Y_pred[mode]   (n_metod, n_próbek)   predykcje
N_used[mode]   (n_metod, n_próbek)   liczba odpytanych drzew
times[mode]    (n_metod,)            czas predykcji w s (mediana z n_repeats)
```

- `add_method` od razu woła `fit(rf, X_train, y_train, X_val, y_val)`. Wyjątek z `fit`
  (np. brak tablicy IB dla tej liczby klas) oznacza, że metoda nie pasuje do lasu;
  `testing.py` łapie go i pomija metodę dla tego zbioru.
- `X_val`, `y_val` (domyślnie `None`) to zbiór walidacyjny dla metod z `calib="val"`.
  `testing.py` tworzy go przy `benchmark.val_size > 0`: po podziale na część uczącą
  i testową odkłada z części uczącej `val_size` **całego** zbioru ([[data#val_split]]:
  `train_test_split` z `test_size = val_size / (1 - udział testu)`, tym samym ziarnem
  i w klasyfikacji ze stratyfikacją), zanim powstanie las. Zbiór testowy się nie zmienia.
- Przy `val_size > 0` i `benchmark.val_forest = "separate"` (domyślnie) przebieg ma dwa lasy,
  każdy z własnym `ForestMethods` i `Benchmark`. Metody out-of-bag i bez kalibracji dostają
  las uczony na całej części uczącej (`forest_data = "train"`), metody z `calib="val"` las
  uczony na niej bez zbioru walidacyjnego (`"train_no_val"`); `X_val` dostaje tylko ten
  drugi. Podział robi `methods_for_forest` (`methods/registry.py`), który odniesienia
  (`rf_sklearn`, `full_voting`, `full_averaging`) daje obu lasom, więc `agree_full` jest
  liczone względem lasu metody. Obie strategie mają więc ten sam budżet danych, a koszt
  odłożenia zbioru walidacyjnego jest częścią porównania. Bez metod z `calib="val"` drugi
  las nie powstaje. `val_forest = "shared"` daje jeden las `"train_no_val"` dla wszystkich
  metod (porównanie samych kalibracji). Kolumny przebiegu `forest_data` i `n_train`
  rozdzielają lasy w pliku wyników i w podsumowaniu.
- W trybie `online` każda próbka idzie osobnym wywołaniem
  `predict_votes_one(x[None, :])` (regresja: `predict_one`), a mierzony czas obejmuje całą
  pętlę.
- W klasyfikacji mierzone jest `predict_votes_*`, a nie `predict_*`: to ten sam przebieg
  (`predict_*` tylko odrzuca głosy), a zwrócenie gotowej tablicy głosów nic nie kosztuje.
  Wcześniej rozkład głosów (`save_proba`) wymagał piątego przebiegu po `n_repeats`
  pomiarach i odtwarzania stanu generatora kolejności; od 2026-11-30 jest brany z ostatniego
  pomiaru. `time_s` mierzy praktycznie to samo co wcześniej, niezależnie od `save_proba`.
