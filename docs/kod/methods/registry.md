---
tags: [moduł, methods, konfiguracja]
źródło: src/methods/registry.py
aliases: [registry.py]
---

# registry — `src/methods/registry.py`

Zamienia bloki `[[methods]]` z `config.toml` na obiekty metod i dzieli je między lasy.

## Stałe

| Nazwa | Rola |
|---|---|
| `MethodSpec` | słownik bloku, np. `{"type": "ib_pruning", "pi": 0.98, "enabled": True}` |
| `ForestData`, `FOREST_DATA` | `"train"` / `"train_no_val"` — na czym uczono las |
| `REFERENCE_TYPES` | `SklearnRF, SklearnRFReg, FullVoting, FullAveraging` — odniesienia potrzebne przy każdym lesie |
| `METHOD_TYPES` | `type` z configu → klasa (tabela niżej) |

| `type` | Klasa | Zadanie |
|---|---|---|
| `full_voting` | [[voting#FullVoting]] | klasyfikacja |
| `ib_pruning` | [[ib_pruning#IBPruning]] | klasyfikacja |
| `hyper` | [[hyper#Hyper]] | klasyfikacja |
| `glee` | [[glee#Glee]] | klasyfikacja |
| `margin` | [[margin#MarginEarlyStop]] | klasyfikacja |
| `own` | [[own#Own]] | klasyfikacja |
| `full_averaging` | [[regression#FullAveraging]] | regresja |
| `ib_reg` | [[regression#IBRegression]] | regresja |
| `glee_reg` | [[regression#GleeRegression]] | regresja |
| `own_reg` | [[own_regression#OwnRegression]] | regresja |

`rf_sklearn` **nie** jest w tabeli — włącza go `benchmark.sklearn_soft_voting`.

## Funkcje

### build_method
```python
def build_method(spec: MethodSpec) -> InferenceMethod
```
1. Kopiuje słownik, wyjmuje `type` i `enabled`.
2. `type == "rf_sklearn"` → `ValueError` z podpowiedzią o `sklearn_soft_voting`.
3. Nieznany `type` → `ValueError` z listą dozwolonych.
4. Pozostałe klucze idą jako argumenty konstruktora; `TypeError` (zły / brakujący
   parametr) jest zamieniany na czytelny `ValueError`.

### build_methods
```python
def build_methods(specs, sklearn_soft_voting=True, task="classification") -> list[InferenceMethod]
```
Nowe, **niedopasowane** metody dla zadania `task`:
1. Jeśli `sklearn_soft_voting` — na początek listy [[voting#SklearnRF]] (albo
   [[regression#SklearnRFReg]] w regresji).
2. Dla każdego bloku: zadanie metody bierze z atrybutu `task` klasy; bloki innego zadania
   i `enabled = false` są pomijane (nawet nie tworzone).
3. Duplikaty nazw → `ValueError` (trzeba dać różne `name`).
4. Pusta lista → `ValueError`.

Wywoływana w [[testing]] raz na początku (walidacja) i dla każdego lasu.

### uses_val
```python
def uses_val(method) -> bool
```
`True`, gdy metoda ma `calib == "val"` (kalibruje się na zbiorze walidacyjnym).

### methods_for_forest
```python
def methods_for_forest(methods, forest_data: ForestData) -> list[InferenceMethod]
```
Filtruje metody dla lasu:
- `"train"` → wszystkie poza `calib = "val"`,
- `"train_no_val"` → tylko `calib = "val"`,
- odniesienia (`REFERENCE_TYPES`) → do obu, żeby `agree_full` i `speedup_vs_full` były
  liczone względem lasu, którego metoda faktycznie używa.

Nieznane `forest_data` → `ValueError`. Zobacz [[testing#Wybór lasów]].
