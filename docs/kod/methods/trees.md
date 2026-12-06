---
tags: [moduł, methods, rdzeń]
źródło: src/quick_inference/trees.py
aliases: [trees.py]
---

# trees — `src/quick_inference/trees.py`

Drzewa lasu bez narzutu walidacji scikit-learn (`FastTree`, `FastRegTree`), wspólne dla
wszystkich metod tego samego lasu.

## Stałe

| Nazwa | Wartość / rola |
|---|---|
| `_FAST_TREES` | `WeakKeyDictionary` las → `(estimators_, lista FastTree)`; cache [[#_fast_trees]] |

## Funkcje

### to_float32
```python
def to_float32(X) -> Features
```
`np.ascontiguousarray(X, dtype=float32)` — format, którego oczekuje `tree_.apply`
w sklearn (bez kopiowania, jeśli już jest w tym formacie).

### _fast_trees
```python
def _fast_trees(rf, tree_cls) -> list
```
Cache list szybkich drzew per las. Jeśli las jest nowy **albo** `rf.estimators_` to już
inny obiekt (las uczony ponownie), buduje `[tree_cls(e) for e in rf.estimators_]`
i zapamiętuje. Dzięki temu wszystkie metody jednego lasu dzielą te same obiekty drzew,
a `WeakKeyDictionary` nie trzyma lasu w pamięci.

### fast_trees
```python
def fast_trees(rf: RandomForestClassifier) -> list[FastTree]
```
[[#_fast_trees]] z `FastTree` — lista w kolejności `rf.estimators_`.

### fast_reg_trees
```python
def fast_reg_trees(rf: RandomForestRegressor) -> list[FastRegTree]
```
To samo dla lasu regresyjnego.

## Klasy

### FastTree
Jedno drzewo klasyfikacyjne bez narzutu walidacji `tree.predict` (`__slots__`).

#### FastTree — konstruktor
Bierze `estimator.tree_`, odrzuca drzewa wielowyjściowe. Zapamiętuje:
- `apply` — metoda `tree_.apply` (próbki → indeksy liści),
- `leaf_class = tree_.value[:, 0, :].argmax(axis=1)` — klasa większościowa każdego węzła,
- `leaf_proba` — wiersze `tree_.value[:, 0, :]` znormalizowane do sumy 1 (rozkład klas węzła,
  jak w `DecisionTreeClassifier.predict_proba`).

#### FastTree.predict
`leaf_class[apply(X)]` — **indeksy** klas (pozycje w `rf.classes_`), nie etykiety.
Wejście musi być już `float32` o dobrym kształcie (sprawdza to [[base#_X32]]).

#### FastTree.predict_proba
`leaf_proba[apply(X)]`, kształt `(n, l)`: prawdopodobieństwa klas drzewa (soft voting).
Używa jej [[glee#Glee]] z `voting="soft"`.

### FastRegTree
Jak [[#FastTree]], ale `leaf_value = tree_.value[:, 0, 0]` (wartość liścia),
`predict` zwraca `float64`.

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### FastTree — drzewo bez narzutu scikit-learn

`tree.predict` ze scikit-learn przy każdym wywołaniu waliduje wejście i zamienia je na
`float32`. Dla jednej próbki to ok. 65 µs z 68 µs całego wywołania, a metody z wczesnym
stopem wołają drzewa pojedynczo, więc bez `FastTree` benchmark mierzył głównie tę
walidację.

`FastTree(estimator)`:

- `leaf_class[liść]` to klasa liścia, liczona raz jako `argmax` wartości liścia
  (`tree_.value`). To ten sam `argmax` co w `tree.predict`, więc remisy w liściu
  rozstrzygają się identycznie (niższy indeks klasy),
- `predict(X)` to `leaf_class[tree_.apply(X)]`: zejście po drzewie i odczyt z tablicy.

Skutki dla reszty kodu:

- `X` trzeba raz zamienić na `float32` (`to_float32`). `tree_.apply` odrzuca inne typy.
- `FastTree` nie sprawdza kształtu. Robi to `InferenceMethod._X32(X)`, wołane raz na
  początku `predict_batch` i `predict_one`.
- `fast_trees(rf)` pamięta listę `FastTree` dla lasu (słownik ze słabymi referencjami,
  więc nie przedłuża życia lasu). Wszystkie metody dopasowane do tego samego lasu dzielą
  jedną listę. Wpis zawiera też `rf.estimators_`: gdy las zostanie nauczony ponownie,
  lista jest budowana od nowa.
- Obsługiwane są tylko drzewa z jednym wyjściem (`n_outputs = 1`).

`SklearnRF` (`rf_sklearn`) też liczy na `FastTree` (od 2026-12-02): soft voting z
`leaf_proba`, identyczny z `rf.predict_proba`, ale bez narzutu wywołania scikit-learn
([[reference#SklearnRF]]).

`FastRegTree` to to samo dla drzewa regresyjnego: `leaf_value[liść]` jest wyjściem drzewa
(`tree_.value[:, 0, 0]`), a `predict(X)` zwraca wartości `float64`. `fast_reg_trees(rf)`
korzysta z tego samego słownika co `fast_trees(rf)`.
