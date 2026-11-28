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
