---
tags: [moduł, benchmark]
źródło: benchmark/measure.py
aliases: [measure.py, runner.py, runner, ForestMethods, measure_forest, Benchmark]
---

# measure — `benchmark/measure.py`

Pomiar metod jednego lasu. `ForestMethods` dopasowuje metody do **jednego** wytrenowanego
lasu i mierzy je w jednym scenariuszu; [[#measure_forest]] mierzy je we wszystkich
scenariuszach na jednym zbiorze testowym i zwraca wiersze pliku wyników **bez kolumn
przebiegu** (te dopisuje [[run#run_forest]]). Metryk nie liczy (robi to [[metrics]]), plików
nie zapisuje (robi to [[storage]]), tożsamości przebiegu nie składa (robi to
[[run#run_metadata]]). Scenariusze `batch` / `online`: [[modes]].

Do 2026-12-02 były to trzy moduły: `forest_methods.py`, `benchmark.py` i `modes.py`; do
2026-12-03 jeden moduł `runner.py` (razem ze scenariuszami). Nazwa `measure` mówi, co moduł
robi, i nie myli się z [[run]].

## ModeResult

`NamedTuple` z wynikami jednego scenariusza; wiersz `i` odpowiada metodzie `names[i]`:

```
y_pred   (n_metod, n_próbek)          predykcje
n_used   (n_metod, n_próbek)          liczba odpytanych drzew
times    (n_metod,)                   czas predykcji w s (mediana z n_repeats)
proba    (n_metod, n_próbek, l)|None  rozkład głosów (float32); None w regresji i bez proba
```

## ForestMethods

### ForestMethods — konstruktor
```python
ForestMethods(rf, X_train, y_train, X_val, y_val)
```
- Zapamiętuje las i dane przekazywane do `fit` każdej metody; `X_val`, `y_val` są `None`,
  gdy las nie ma zbioru walidacyjnego.
- `task` wykrywany z typu lasu; `classes` (pusta tablica w regresji), `T`, `l`, `y_dtype`
  (typ predykcji: `float` w regresji, typ `classes` w klasyfikacji).
- Zaczyna bez metod: [[run]] dodaje je po jednej przez [[#add_method]], żeby błąd `fit`
  jednej nie przerywał reszty. (Do 2026-12-03 konstruktor przyjmował też listę metod,
  z domyślnymi odniesieniami; nikt z tego nie korzystał.)

### names
Właściwość: lista nazw metod w kolejności dodania.

### add_method
```python
def add_method(method) -> None
```
Odrzuca powtórzoną nazwę, wywołuje
`method.fit(rf, X_train, y_train, X_val, y_val)` i dopisuje metodę. Wyjątki z `fit`
przechodzą wyżej (w [[run]] metoda jest wtedy pomijana). Czas `fit` trafia do
`fit_times[nazwa]` (tylko do logu [[run]], nie do pliku wyników).

### _predict
```python
def _predict(method, X, mode) -> (y, n_used, votes)
```
Klasyfikacja: `batch` → [[base#predict_votes_batch]], `online` →
[[base#predict_votes_one]] dla każdego wiersza i złożenie wyników w tablice (głosy:
`np.stack`). Regresja: `predict_batch` / `predict_one`, `votes = None`. Jedna gałąź na
scenariusz; wybór funkcji według zadania jest poza pętlą po próbkach, bo cała praca
`_predict` jest mierzona (bez dodatkowych wywołań na próbkę).

### ForestMethods.run
```python
def run(X, mode="batch", n_repeats=1, proba=False) -> ModeResult
```
1. [[modes#check_modes]].
2. Macierze `Y (metody × próbki)` w typie `y_dtype`, `N`, wektor `times`.
3. Każda metoda jest uruchamiana `n_repeats` razy ([[#_predict]]), czas
   `perf_counter`; zapisywana jest **mediana** czasów (odporna na zakłócenia),
   a predykcje i głosy z ostatniego powtórzenia. Metody z kolejnością drzew
   ([[base#TreeOrder]]) przed każdym powtórzeniem, poza pomiarem, dostają
   [[base#reset_rng]]: wszystkie powtórzenia i scenariusze losują te same permutacje co
   pierwsza predykcja po `fit`, więc przy `order = "random"` wynik nie zależy od
   `n_repeats` ani od listy scenariuszy, a powtórzenia mierzą tę samą pracę.
4. `proba=True` (klasyfikacja): **po** pomiarach, poza mierzonym czasem, rozkład głosów
   z głosów ostatniego pomiaru ([[base#proba_from_votes]]) → `ModeResult.proba`. Nie ma
   drugiego przebiegu: rozkład dotyczy tych samych drzew co zapisane predykcje, także przy
   `order = "random"`, a stan generatora po przebiegu jest taki sam jak bez `proba`.
   Zgodność argmax z `y_pred` jest sprawdzana (`RuntimeError`).

Wyników nie zapamiętuje: zwraca [[#ModeResult]]. Wywoływana z [[#measure_forest]].

## measure_forest
```python
def measure_forest(fm, X_test, y_test, test_idx, modes, n_online, n_repeats,
                   save_proba) -> pd.DataFrame
```
1. Dla każdego scenariusza ([[modes#check_modes]]) [[#ForestMethods.run]] na `X_test[:n]`
   (`n = n_test` dla `batch`, `min(n_online, n_test)` dla `online`; z `proba=save_proba`).
2. `finished_at` — koniec pomiaru wszystkich scenariuszy (ISO, z dokładnością do sekund).
   Do 2026-12-03 kolumna nazywała się `date` i trzymała chwilę utworzenia obiektu
   `Benchmark`, czyli **przed** pomiarem.
3. Wiersz na (scenariusz, metoda) w układzie pliku wyników ([[storage]]):
   - `mode`, `method`, `method_type` ([[registry#method_type]]), `params`
     ([[base#method_params / params_json]]), `pi`, `delta`, `time_s`. Opis metody jest
     brany po pomiarze, więc `delta` (w regresji ustalane w `fit`) jest już znane.
   - Tablice: `y_true` (pierwsze `n` etykiet), `y_pred`, `n_used` i `test_idx` (pierwsze
     `n` indeksów wierszy zbioru, `int32`; [[data#make_splits]]), więc
     `y_true == y[test_idx]` w obu scenariuszach.
   - Przy `save_proba`, w klasyfikacji, w `batch` i `online`: `y_proba` (rozkład głosów
     spłaszczony wierszami, `float32`) i `proba_classes` (`rf.classes_`).
   - `finished_at` (pochodzenie).

Kolumn przebiegu nie ma: [[run#run_forest]] dopisuje do ramki metadane z
[[run#run_metadata]] i przekazuje ją do [[storage#add]]. Kolejność kolumn ustala przy zapisie
[[storage]] (`COLUMNS`).

Do 2026-12-06 była tu klasa `Benchmark` (konstruktor kopiował dane, `run()` wypełniał
`results` i `finished_at`, `to_frame()` składał wiersze) oraz `run_settings` (część
tożsamości przebiegu). Klasa była funkcją z ukrytą kolejnością wywołań: `to_frame()` przed
`run()` dawało pustą ramkę z `finished_at = None`.

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### ForestMethods — metody jednego lasu

- `add_method` od razu woła `fit(rf, X_train, y_train, X_val, y_val)`. Wyjątek z `fit`
  (np. brak tablicy IB dla tej liczby klas) oznacza, że metoda nie pasuje do lasu;
  [[run]] łapie go i pomija metodę dla tego zbioru.
- `X_val`, `y_val` (`None` bez zbioru walidacyjnego) to zbiór walidacyjny dla metod z `calib="val"`.
  [[run]] tworzy go przy `benchmark.val_size > 0`: po podziale na część uczącą
  i testową odkłada z części uczącej `val_size` **całego** zbioru ([[data#val_split]]:
  `train_test_split` z `test_size = val_size / (1 - udział testu)`, tym samym ziarnem
  i w klasyfikacji ze stratyfikacją), zanim powstanie las. Zbiór testowy się nie zmienia.
- Przy `val_size > 0` i `benchmark.val_forest = "separate"` (domyślnie) przebieg ma dwa lasy,
  każdy z własnym `ForestMethods`. Metody out-of-bag i bez kalibracji dostają
  las uczony na całej części uczącej (`train_set = "train"`), metody z `calib="val"` las
  uczony na niej bez zbioru walidacyjnego (`"train_no_val"`); `X_val` dostaje tylko ten
  drugi. Podział ustala [[run#plan_forests]] przez [[methods#methods_for_forest]], który odniesienia
  (`rf_sklearn`, `full_voting`, `full_averaging`) daje obu lasom, więc `agree_full` jest
  liczone względem lasu metody. Obie strategie mają więc ten sam budżet danych, a koszt
  odłożenia zbioru walidacyjnego jest częścią porównania. Bez metod z `calib="val"` drugi
  las nie powstaje. `val_forest = "shared"` daje jeden las `"train_no_val"` dla wszystkich
  metod (porównanie samych kalibracji). Kolumny przebiegu `train_set` i `n_train`
  rozdzielają lasy w pliku wyników i w podsumowaniu.
- W trybie `online` każda próbka idzie osobnym wywołaniem
  `predict_votes_one(x[None, :])` (regresja: `predict_one`), a mierzony czas obejmuje całą
  pętlę.
- W klasyfikacji mierzone jest `predict_votes_*`, a nie `predict_*`: to ten sam przebieg
  (`predict_*` tylko odrzuca głosy), a zwrócenie gotowej tablicy głosów nic nie kosztuje.
  Wcześniej rozkład głosów (`save_proba`) wymagał piątego przebiegu po `n_repeats`
  pomiarach i odtwarzania stanu generatora kolejności; od 2026-11-30 jest brany z ostatniego
  pomiaru. `time_s` mierzy praktycznie to samo co wcześniej, niezależnie od `save_proba`.

### measure_forest — jeden las, jeden zbiór testowy

Pomiar nie liczy metryk: zbiera dane surowe, które idą do pliku wyników
([[storage#Plik wyników|storage: Plik wyników]]). Metryki liczy z pliku `analysis/`
([[metrics#Analiza — metryki z pliku wyników|metrics: Analiza — metryki z pliku wyników]]).

- Tryb `batch` używa całego `X_test`, tryb `online` pierwszych `n_online` próbek.
- Nikt nie trzyma wyników: `ForestMethods.run` zwraca [[#ModeResult]], a `measure_forest`
  od razu ramkę. Do 2026-12-02 dwie klasy miały własne kopie wyników i opisu metod,
  a `release()` zwalniało las po pomiarze. [[run]] trzyma las i ramkę w zmiennych
  lokalnych jednej funkcji ([[run#run_forest]]), więc znikają razem po zapisie przebiegu.

### Regresja w benchmarku

`ForestMethods` rozpoznaje zadanie po typie lasu (`task`). Dla `RandomForestRegressor`
`classes` jest pustą tablicą, `l = 0`, a `y_pred` ma typ `float` (`y_dtype`). `delta` metody (po
`fit`) trafia do kolumny `delta` pliku wyników. Jest potrzebne, bo `delta_std` daje
w każdym przebiegu inną tolerancję. Metryki regresji: [[metrics#method_metrics]].
