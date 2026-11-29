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
przechodzą wyżej (w [[testing]] metoda jest wtedy pomijana).

### index
Pozycja metody o danej nazwie.

### _run_method
```python
def _run_method(method, X, mode) -> (y, n_used)
```
`batch` → `method.predict_batch(X)`; `online` → `predict_one(x[None, :])` dla każdego
wiersza i złożenie wyników w tablice.

### run
```python
def run(X, mode="batch", n_repeats=1, proba=False) -> RunResult
```
1. [[modes#check_modes]].
2. Macierze `Y (metody × próbki)` w typie `classes` (w regresji `float64`), `N`, wektor
   `times`.
3. Każda metoda jest uruchamiana `n_repeats` razy, czas `perf_counter`;
   zapisywana jest **mediana** czasów (odporna na zakłócenia), a predykcje z ostatniego
   powtórzenia.
4. Wyniki zapisywane też w `self.Y_pred[mode]`, `N_used[mode]`, `times[mode]`.
5. `proba=True` (klasyfikacja): **po** pomiarach, poza mierzonym czasem, każda metoda
   liczy rozkład głosów → `self.proba[mode]` (metody × próbki × klasy, `float32`):
   `batch` — [[base#predict_proba_batch]], `online` — drugi przebieg próbka po próbce
   ([[base#predict_proba_one]], `_proba_method`), który odtwarza pierwszy. Metody z generatorem (`order = "random"`) dostają stan generatora sprzed
   ostatniego pomiaru (kopiowany przed startem stopera), więc rozkład dotyczy tych samych
   drzew co zapisane predykcje; zgodność argmax z `y_pred` jest sprawdzana
   (`RuntimeError`). Stan generatora po przebiegu jest taki sam jak bez `proba`.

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
  i testową odkłada z części uczącej `val_size` **całego** zbioru (drugi
  `train_test_split` z `test_size = val_size / (1 - test_size)` i tym samym ziarnem),
  zanim powstanie las. Zbiór testowy się nie zmienia.
- Przy `val_size > 0` i `benchmark.val_forest = "separate"` (domyślnie) seed ma dwa lasy,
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
- W trybie `online` każda próbka idzie osobnym wywołaniem `predict_one(x[None, :])`,
  a mierzony czas obejmuje całą pętlę.
