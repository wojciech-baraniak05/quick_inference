---
tags: [moduł, methods, konfiguracja]
źródło: src/quick_inference/methods/registry.py
aliases: [registry.py]
---

# registry — `src/quick_inference/methods/registry.py`

> Opis: [[Konfiguracja]]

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
| `margin_pi` | [[margin#MarginPi]] | klasyfikacja |
| `margin_wc` | [[margin#MarginWorstCase]] | klasyfikacja |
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

Wywoływana w [[run]] raz na początku (walidacja) i dla każdego lasu.

### method_type
```python
def method_type(method) -> str
```
Klucz typu metody: klucz `METHOD_TYPES` jej klasy, `"rf_sklearn"` dla `SklearnRF`
/ `SklearnRFReg`, nazwa klasy dla klasy spoza rejestru. Kolumna `method_type` pliku wyników.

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

Nieznane `forest_data` → `ValueError`. Zobacz [[run#Wybór lasów]].

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

`src/quick_inference/methods/registry.py` zamienia bloki `[[methods]]` z `config.toml` na obiekty:

```python
{"type": "ib_pruning", "pi": 0.98}      # -> IBPruning(pi=0.98)
{"type": "margin", "k": 0.0}            # -> MarginEarlyStop(k=0.0)
{"type": "margin_pi", "pi": 0.98}       # -> MarginPi(pi=0.98)
{"type": "margin_wc", "rule": "normal", "k": 2.0}  # -> MarginWorstCase(rule="normal", k=2.0)
```

- `type` wybiera klasę z `METHOD_TYPES`, `enabled = false` wyłącza blok, a wszystkie
  pozostałe klucze są argumentami konstruktora. Zły argument daje `ValueError`
  z komunikatem konstruktora.
- `rf_sklearn` nie jest w `METHOD_TYPES`: włącza się przez
  `benchmark.sklearn_soft_voting` i wtedy trafia na początek listy metod.
- `build_methods(specs, sklearn_soft_voting, task)` tworzy tylko bloki, których klasa ma
  `task` równe podanemu (`benchmark.task` z configu). Jeden `config.toml` może więc
  zawierać metody klasyfikacyjne i regresyjne naraz. Dla regresji `rf_sklearn` to
  `SklearnRFReg`.
- `build_methods` zwraca **nowe, niedopasowane** instancje. [[run]] woła je dla
  każdego lasu, bo `fit` dobiera metodę do konkretnego lasu.
- Nazwy metod muszą być różne; dwa bloki o tych samych parametrach wymagają różnych
  `name`.

`src/quick_inference/benchmark/config.py` czyta `config.toml` przy imporcie i wystawia wartości jako stałe modułu.
Brak klucza w pliku daje `KeyError` przy imporcie. Wyjątki: brak `max_depth` w `[forest]`
(albo `max_depth = "none"`) oznacza drzewa bez limitu głębokości, brak
`[forest.per_dataset.<zbiór>]` brak nadpisań (`forest_params(zbiór)` zwraca wtedy
`n_trees` i `max_depth` z `[forest]`), brak `task` w `[benchmark]` oznacza klasyfikację,
brak `drop_columns` pustą listę, a brak `val_size` zero (bez zbioru walidacyjnego).
