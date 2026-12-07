---
tags: [moduł, benchmark, konfiguracja]
źródło: benchmark/methods.py
aliases: [methods.py]
---

# methods — `benchmark/methods.py`

Metody według configu benchmarku: bloki `[[methods]]` dla zadania, `rf_sklearn`
(`sklearn_soft_voting`) i podział metod między lasy przy zbiorze walidacyjnym. Pojedynczą
metodę ze słownika buduje biblioteka ([[registry#build_method]]). Do 2026-12-02 te funkcje
były w `registry.py` biblioteki; to reguły benchmarku, więc zostały poza nią.

## Stałe

| Nazwa | Rola |
|---|---|
| `TrainSet` | `"train"` / `"train_no_val"` — na czym uczono las (kolumna `train_set`; do 2026-12-03 `ForestData` i kolumna `forest_data`) |
| `REFERENCE_TYPES` | `SklearnRF, SklearnRFReg, FullVoting, FullAveraging` — odniesienia potrzebne przy każdym lesie |

## Funkcje

### build_methods
```python
def build_methods(specs, sklearn_soft_voting=True, task="classification") -> list[InferenceMethod]
```
Nowe, **niedopasowane** metody dla zadania `task`:
1. Jeśli `sklearn_soft_voting` — na początek listy [[reference#SklearnRF]] (albo
   [[reference#SklearnRFReg]] w regresji).
2. Dla każdego bloku: zadanie metody bierze z atrybutu `task` klasy; bloki innego zadania
   i `enabled = false` są pomijane (nawet nie tworzone).
3. Duplikaty nazw → `ValueError` (trzeba dać różne `name`).
4. Pusta lista → `ValueError`.
5. Blok z `type = "rf_sklearn"` → `ValueError` z podpowiedzią o `sklearn_soft_voting`.

Wywoływana w [[run]] raz na początku (walidacja) i dla każdego lasu.

### uses_val
```python
def uses_val(method) -> bool
```
`True`, gdy metoda ma `calib == "val"` (kalibruje się na zbiorze walidacyjnym).

### methods_for_forest
```python
def methods_for_forest(methods, train_set: TrainSet) -> list[InferenceMethod]
```
Filtruje metody dla lasu:
- `"train"` → wszystkie poza `calib = "val"`,
- `"train_no_val"` → tylko `calib = "val"`,
- odniesienia (`REFERENCE_TYPES`) → do obu, żeby `agree_full` i `speedup_vs_full` były
  liczone względem lasu, którego metoda faktycznie używa.

Woła ją tylko [[run#plan_forests]], który raz ustala metody każdego lasu (do 2026-12-06
także [[run#todo_methods]] przy każdym lesie, pod osobną flagą, i ze sprawdzaniem
`train_set` względem stałej `TRAIN_SETS`). Zobacz [[run#Wybór lasów]].

## Szczegóły implementacji

- `build_methods(specs, sklearn_soft_voting, task)` tworzy tylko bloki, których klasa ma
  `task` równe podanemu (`benchmark.task` z configu). Jeden `config.toml` może więc
  zawierać metody klasyfikacyjne i regresyjne naraz. Dla regresji `rf_sklearn` to
  `SklearnRFReg`.
- `build_methods` zwraca **nowe, niedopasowane** instancje. [[run]] woła je dla
  każdego lasu, bo `fit` dobiera metodę do konkretnego lasu.
- Nazwy metod muszą być różne; dwa bloki o tych samych parametrach wymagają różnych
  `name`.
