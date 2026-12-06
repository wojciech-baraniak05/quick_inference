---
tags: [moduł, methods, rdzeń]
źródło: src/quick_inference/types.py
aliases: [types.py]
---

# types — `src/quick_inference/types.py`

Aliasy typów wspólne dla metod, benchmarku i analizy (patrz [[Słownik#Typy]]). Moduł nie
importuje nic z pakietu, więc każdy inny moduł może go importować.

## Stałe

| Nazwa | Wartość / rola |
|---|---|
| `ORDERS` | `("fixed", "shuffled", "random")` |
| `CALIBS` | `("oob", "val")` |
| `CALIB_SUFFIX` | `{"oob": "", "val": "_val"}`: przyrostek nazwy dla `calib`, wspólny dla [[hyper#Hyper]], [[own#Own]] i metod MARGIN ([[base#SUFFIXES]]) |

## Aliasy

Aliasy zdefiniowane w `types.py` i używane w całym kodzie:

| Alias | Co oznacza |
|---|---|
| `Features` | cechy w formacie drzew scikit-learn: `float32`, kształt `(n, n_cech)` |
| `IntArray` | tablica liczb całkowitych: głosy `(n, l)`, indeksy klas, liczby drzew, progi |
| `FloatArray` | tablica `float64` (a priori, marginesy, czasy) |
| `BoolArray` | maska logiczna |
| `Labels` | etykiety klas w typie `rf.classes_` (dowolny dtype) |
| `Prediction` | `(y_pred, n_used)`: etykiety i liczba odpytanych drzew dla każdej próbki |
| `Order` | `"fixed"`, `"shuffled"` albo `"random"` ([[base#Pętle wczesnego stopu (SequentialPruning)|base: Pętle wczesnego stopu]]) |
| `Multiclass` | `"full"`, `"pair"` albo liczba `k >= 2`: tablica dla wszystkich klas albo dla lidera i `k − 1` najsilniejszych rywali (`"pair"` = 2) |
| `Calib` | `"oob"` albo `"val"`: na czym kalibrują się HYPER, metody własne i MARGIN ([[calib_data#Szczegóły implementacji|calib_data: Szczegóły implementacji]]) |
| `Task` | `"classification"` albo `"regression"` |
| `Suffix` | przyrostek nazwy dla wartości parametru: `{wartość: przyrostek}` albo funkcja wartości ([[base#SUFFIXES]]) |
| `Forest` | `RandomForestClassifier` albo `RandomForestRegressor` |

Inne aliasy są przy kodzie, który ich używa: `Ranking`, `Rule` (`margin.py`),
`SmoothMode`, `PriorBalance` (`hyper.py`), `Interval` (`glee.py`), `CalibMode`
(`calibration.py`), `MethodSpec` (`registry.py`), `Votes` (`ib_pruning.py`);
w benchmarku `Mode` ([[modes]]) i `ModeResult` ([[measure]]).
