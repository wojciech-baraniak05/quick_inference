---
tags: [moduł, benchmark]
źródło: src/quick_inference/benchmark/runner.py
aliases: [runner.py, ForestMethods, Benchmark, scenariusze]
---

# runner — `src/quick_inference/benchmark/runner.py`

Pomiar metod jednego lasu. `ForestMethods` dopasowuje metody do **jednego** wytrenowanego
lasu i mierzy je w jednym scenariuszu; `Benchmark` zbiera wyniki scenariuszy na jednym
zbiorze testowym i zamienia je na wiersze pliku wyników. Metryk nie liczy (robi to
[[metrics]]). Do 2026-12-02 były to trzy moduły: `forest_methods.py`, `benchmark.py`
i `modes.py`.

## Scenariusze

- `batch` — cały `X_test` jednym wywołaniem `predict_batch`,
- `online` — każda próbka osobno przez `predict_one` (pierwsze `n_online` próbek);
  pokazuje narzut na pojedyncze wywołanie.

`Mode = Literal["batch", "online"]`, `SUPPORTED_MODES = ("batch", "online")`.

### check_modes
```python
def check_modes(modes: Sequence[str]) -> tuple[Mode, ...]
```
Nieznane scenariusze albo pusta lista → `ValueError`. Zwraca krotkę z typem `Mode`.
Wywoływana w [[config#load_config]] (klucz `modes`), [[#Benchmark.run]]
i [[#ForestMethods.run]].

## ModeResult

`NamedTuple` z wynikami jednego scenariusza; wiersz `i` odpowiada metodzie `names[i]`:

```
y_pred   (n_metod, n_próbek)          predykcje
n_used   (n_metod, n_próbek)          liczba odpytanych drzew
times    (n_metod,)                   czas predykcji w s (mediana z n_repeats)
proba    (n_metod, n_próbek, l)|None  rozkład głosów (float32); None w regresji i bez proba
```

## run_settings
```python
def run_settings(task, T, l, n_test, n_online, n_repeats) -> dict
```
Ustawienia przebiegu, które `Benchmark` dopisuje do metadanych: `task, T, l, n_test,
n_online = min(n_online, n_test), n_repeats`. Osobna funkcja, bo [[run]] z `--resume`
składa z niej tożsamość przebiegu **przed** treningiem lasu ([[storage#StoredRuns]]); obie
strony korzystają z tego samego kodu, więc nie mogą się rozjechać.

## ForestMethods

### ForestMethods — konstruktor
```python
ForestMethods(rf, methods=None, X_train=None, y_train=None, X_val=None, y_val=None)
```
- Zapamiętuje las i dane przekazywane do `fit` każdej metody.
- `task` wykrywany z typu lasu; `classes` (pusta tablica w regresji), `T`, `l`.
- `methods=None` → domyślne odniesienia: `[SklearnRF(), FullVoting()]` albo
  `[SklearnRFReg(), FullAveraging()]`. [[run]] podaje `methods=[]` i dodaje metody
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
przechodzą wyżej (w [[run]] metoda jest wtedy pomijana). Czas `fit` trafia do
`fit_times[nazwa]` (tylko do logu [[run]], nie do pliku wyników).

### index
Pozycja metody o danej nazwie.

### _predict
```python
def _predict(method, X, mode) -> (y, n_used, votes)
```
Klasyfikacja: `batch` → [[base#predict_votes_batch]], `online` →
[[base#predict_votes_one]] dla każdego wiersza i złożenie wyników w tablice (głosy:
`np.stack`). Regresja: `predict_batch` / `predict_one`, `votes = None`.

### ForestMethods.run
```python
def run(X, mode="batch", n_repeats=1, proba=False) -> ModeResult
```
1. [[#check_modes]].
2. Macierze `Y (metody × próbki)` w typie `classes` (w regresji `float64`), `N`, wektor
   `times`.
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

Wyników nie zapamiętuje: zwraca [[#ModeResult]]. Wywoływana z [[#Benchmark.run]].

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
- `metadata` z [[run]] uzupełniana o [[#run_settings]] (`task, T, l, n_test,
  n_online, n_repeats`) i `date` (ISO, z dokładnością do sekund).
- `save_proba` — czy `run` liczy też rozkład głosów (klasyfikacja, poza pomiarem czasu,
  [[#ForestMethods.run]]).
- `results: dict[Mode, ModeResult]` — wyniki policzonych scenariuszy.

### Benchmark.run
```python
def run(modes=SUPPORTED_MODES) -> Self
```
Dla każdego scenariusza [[#ForestMethods.run]] na `X_test[:n]` (`n = n_test` dla `batch`,
`n_online` dla `online`; z `proba=save_proba`), wynik do `results[mode]`.

### to_frame
```python
def to_frame() -> pd.DataFrame
```
Wynik w układzie pliku wyników ([[storage]]): wiersz na (scenariusz, metoda).
- Kolumny przebiegu = metadane skalarne (listy i słowniki są pomijane).
- `mode`, `method`, `method_type` ([[registry#method_type]]), `params`
  ([[base#method_params / params_json]]), `pi`, `delta`, `time_s`. Opis metody jest brany
  z metod w `models` w chwili wywołania, więc `delta` (w regresji ustalane w `fit`) jest
  już znane.
- Tablice: `y_true` (pierwsze `n` etykiet), `y_pred`, `n_used`, oraz `test_idx`
  (pierwsze `n` indeksów, gdy podano), więc `y_true == y[test_idx]` w obu scenariuszach.
- Przy `save_proba` (domyślnie `True`), klasyfikacja, `batch` i `online`: `y_proba`
  (rozkład głosów spłaszczony wierszami, `float32`) i `proba_classes` (`rf.classes_`).

Wołane przez [[suite#add]].

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### ForestMethods — metody jednego lasu

- `add_method` od razu woła `fit(rf, X_train, y_train, X_val, y_val)`. Wyjątek z `fit`
  (np. brak tablicy IB dla tej liczby klas) oznacza, że metoda nie pasuje do lasu;
  [[run]] łapie go i pomija metodę dla tego zbioru.
- `X_val`, `y_val` (domyślnie `None`) to zbiór walidacyjny dla metod z `calib="val"`.
  [[run]] tworzy go przy `benchmark.val_size > 0`: po podziale na część uczącą
  i testową odkłada z części uczącej `val_size` **całego** zbioru ([[data#val_split]]:
  `train_test_split` z `test_size = val_size / (1 - udział testu)`, tym samym ziarnem
  i w klasyfikacji ze stratyfikacją), zanim powstanie las. Zbiór testowy się nie zmienia.
- Przy `val_size > 0` i `benchmark.val_forest = "separate"` (domyślnie) przebieg ma dwa lasy,
  każdy z własnym `ForestMethods` i `Benchmark`. Metody out-of-bag i bez kalibracji dostają
  las uczony na całej części uczącej (`forest_data = "train"`), metody z `calib="val"` las
  uczony na niej bez zbioru walidacyjnego (`"train_no_val"`); `X_val` dostaje tylko ten
  drugi. Podział robi [[registry#methods_for_forest]], który odniesienia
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

### Benchmark — jeden las, jeden zbiór testowy

Benchmark nie liczy metryk: zbiera dane surowe, które idą do pliku wyników
([[storage#Plik wyników|storage: Plik wyników]]). Metryki liczy z pliku `analysis/`
([[metrics#Analiza — metryki z pliku wyników|metrics: Analiza — metryki z pliku wyników]]).

- Tryb `batch` używa całego `X_test`, tryb `online` pierwszych `n_online` próbek.
- Wyniki są tylko w `Benchmark.results`; `ForestMethods.run` ich nie trzyma. Do 2026-12-02
  obie klasy miały własne kopie wyników i opisu metod, a `release()` zwalniało las po
  pomiarze. Teraz [[run]] trzyma las i benchmark w zmiennych lokalnych jednej funkcji
  ([[run#run_forest]]), więc znikają razem po zapisie przebiegu.

### Regresja w benchmarku

`ForestMethods` rozpoznaje zadanie po typie lasu (`task`). Dla `RandomForestRegressor`
`classes` jest pustą tablicą, `l = 0`, a `y_pred` ma typ `float64`. `delta` metody (po
`fit`) trafia do kolumny `delta` pliku wyników. Jest potrzebne, bo `delta_std` daje
w każdym przebiegu inną tolerancję. Metryki regresji: [[metrics#method_metrics]].
