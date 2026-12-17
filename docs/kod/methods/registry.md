---
tags: [moduł, methods, konfiguracja]
źródło: src/quick_inference/registry.py
aliases: [registry.py]
---

# registry — `src/quick_inference/registry.py`

> Opis: [[Konfiguracja]]

Rejestr metod biblioteki: klucz typu → klasa i budowa metody ze słownika parametrów (np.
bloku `[[methods]]` configu benchmarku). Wybór metod według configu i ich podział między
lasy są w benchmarku: [[methods|benchmark/methods]].

## Stałe

| Nazwa | Rola |
|---|---|
| `MethodSpec` | słownik bloku, np. `{"type": "ib_pruning", "pi": 0.98, "enabled": True}` |
| `METHOD_TYPES` | `type` z configu → klasa (tabela niżej) |

| `type` | Klasa | Zadanie |
|---|---|---|
| `full_voting` | [[reference#FullVoting]] | klasyfikacja |
| `ib_pruning` | [[ib_pruning#IBPruning]] | klasyfikacja |
| `hyper` | [[hyper#Hyper]] | klasyfikacja |
| `glee` | [[glee#Glee]] | klasyfikacja |
| `margin` | [[margin#MarginEarlyStop]] | klasyfikacja |
| `margin_pi` | [[margin#MarginPi]] | klasyfikacja |
| `margin_wc` | [[margin#MarginWorstCase]] | klasyfikacja |
| `own` | [[own#Own]] | klasyfikacja |
| `softmax` | [[softmax#SoftmaxStop]] | klasyfikacja |
| `full_averaging` | [[reference#FullAveraging]] | regresja |
| `glee_reg` | [[glee_regression#GleeRegression]] | regresja |
| `own_reg` | [[own_regression#OwnRegression]] | regresja |

`rf_sklearn` **nie** jest w tabeli — w benchmarku włącza go `benchmark.sklearn_soft_voting`
([[methods#build_methods]]).

## Funkcje

### build_method
```python
def build_method(spec: MethodSpec) -> InferenceMethod
```
1. Kopiuje słownik, wyjmuje `type` i `enabled`.
2. Nieznany `type` (także `"rf_sklearn"`) → `ValueError` z listą dozwolonych.
3. Pozostałe klucze idą jako argumenty konstruktora; `TypeError` (zły / brakujący
   parametr) jest zamieniany na czytelny `ValueError`.

### method_type
```python
def method_type(method) -> str
```
Klucz typu metody: klucz `METHOD_TYPES` jej klasy, `"rf_sklearn"` dla `SklearnRF`
/ `SklearnRFReg`, nazwa klasy dla klasy spoza rejestru (także dla podklasy klasy z rejestru:
słownik `_TYPE_KEYS` patrzy na dokładny typ). Kolumna `method_type` pliku wyników.

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

`build_method` zamienia słownik (blok `[[methods]]` configu) na obiekt:

```python
{"type": "ib_pruning", "pi": 0.98}      # -> IBPruning(pi=0.98)
{"type": "margin", "k": 0.0}            # -> MarginEarlyStop(k=0.0)
{"type": "margin_pi", "pi": 0.98}       # -> MarginPi(pi=0.98)
{"type": "margin_wc", "rule": "normal", "k": 2.0}  # -> MarginWorstCase(rule="normal", k=2.0)
```

- `type` wybiera klasę z `METHOD_TYPES`, `enabled = false` wyłącza blok, a wszystkie
  pozostałe klucze są argumentami konstruktora. Zły argument daje `ValueError`
  z komunikatem konstruktora.
- `rf_sklearn` nie jest w `METHOD_TYPES`: w benchmarku włącza się przez
  `benchmark.sklearn_soft_voting` i trafia na początek listy metod
  ([[methods#build_methods]]).
