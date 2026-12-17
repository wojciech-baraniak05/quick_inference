---
tags: [moduł, methods, rdzeń]
źródło: src/quick_inference/trees.py
aliases: [trees.py]
---

# trees — `src/quick_inference/trees.py`

Drzewa lasu bez narzutu walidacji scikit-learn (`FastTree`, `FastRegTree`) oraz członkowie
baggingu modeli liniowych i sieci MLP (`FastNet`), wspólni dla wszystkich metod tego samego
zespołu.

## Stałe

| Nazwa | Wartość / rola |
|---|---|
| `_FAST_TREES` | `WeakKeyDictionary` zespół → `(estimators_, lista członków)`; cache [[#_cached]] |
| `ACTIVATIONS` | aktywacje warstw ukrytych `MLPClassifier`: `relu`, `tanh`, `logistic` (`scipy.special.expit`, bez ostrzeżenia o przepełnieniu `np.exp`), `identity` |

## Funkcje

### to_float32
```python
def to_float32(X) -> Features
```
`np.ascontiguousarray(X, dtype=float32)` — format, którego oczekuje `tree_.apply`
w sklearn (bez kopiowania, jeśli już jest w tym formacie).

### _cached
```python
def _cached(rf, build) -> list
```
Cache list szybkich członków per zespół. Jeśli zespół jest nowy **albo** `rf.estimators_`
to już inny obiekt (zespół uczony ponownie), woła `build()` i zapamiętuje wynik. Dzięki temu
wszystkie metody jednego zespołu dzielą te same obiekty, a `WeakKeyDictionary` nie trzyma
zespołu w pamięci.

### fast_trees
```python
def fast_trees(rf: RandomForestClassifier | BaggingClassifier) -> list
```
[[#_cached]] — lista w kolejności `rf.estimators_`: `FastTree` dla lasu losowego,
[[#FastNet]] dla `BaggingClassifier` (członek i jego kolumny z `rf.estimators_features_`).
Nazwa została, więc [[base#ClassificationMethod._bind_forest]] i [[calib_data]] obsługują
bagging bez zmian.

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

### FastNet
Członek `BaggingClassifier` bez narzutu walidacji `predict`: model liniowy
(`LogisticRegression`, `LinearSVC`: sieć bez warstw ukrytych) albo `MLPClassifier`, sam albo
w `Pipeline(StandardScaler, model)`. Ma tylko `predict`, więc nadaje się wyłącznie do hard
votingu (szczegóły: [[#FastNet — członek baggingu]]).

#### FastNet — konstruktor
`FastNet(estimator, features, n_features)`:
- skaler wchodzi w pierwszą warstwę: `W0 / s`, `b0 − mu · (W0 / s)`,
- wagi z `coefs_` / `intercepts_` (MLP, aktywacja z [[#Stałe|ACTIVATIONS]]) albo
  `coef_.T` / `intercept_` (model liniowy); brak obu albo inny krok Pipeline → `ValueError`,
- pierwsza warstwa rozwinięta na wszystkie `n_features` cech zespołu: wiersz `j` dodany do
  cechy `features[j]` (zera dla cech, których członek nie widział; suma, gdy
  `bootstrap_features` powtórzy cechę),
- `classes = estimator.classes_` jako indeksy klas zespołu.

#### FastNet.predict
Przejście w `float64`, aktywacja między warstwami. Jedno wyjście (członek zna dwie klasy):
`classes[z > 0]`; więcej: `classes[argmax z]`. **Indeksy** klas zespołu, jak `FastTree.predict`.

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

### FastNet — członek baggingu

`BaggingClassifier` uczy członków na `y` zakodowanym `0..l-1`, więc `classes_` członka to
od razu indeksy klas zespołu. Członek, którego bootstrap nie trafił jakiejś klasy, zna ich
mniej (i przy dwóch klasach ma jedno wyjście), stąd mapa `classes`. Wyjątek: model
przyjmujący `sample_weight` bez Pipeline (sama `LogisticRegression`) dostaje od baggingu
wszystkie wiersze z wagami = krotności w bootstrapie, więc zna każdą klasę.

Przy `max_features < 1` członek widzi tylko kolumny `estimators_features_` (w dowolnej
kolejności). Rozwinięcie pierwszej warstwy na pełne `X` sprawia, że `predict` bierze to samo
wejście co `FastTree`, bez wycinania kolumn przy każdym wywołaniu.

Wyjście: `logistic(z) > 0,5` (MLP, `LogisticRegression`) i `decision_function > 0`
(`LinearSVC`) to to samo co `z > 0`; softmax jest monotoniczny, więc `argmax` wyjść to
`argmax` prawdopodobieństw (remis → niższy indeks, jak w sklearn). Liczone w `float64`
na wejściu `float32` z [[base#_X32]]: w `float32` próbki tuż przy granicy decyzji mogłyby
dostać inną klasę niż `estimator.predict`. Test porównuje z `predict` członka na tym samym
wejściu zaokrąglonym do `float32`.

Koszt: ok. 7 µs na członka i próbkę dla MLP z 16 neuronami (FastTree: ok. 2,6 µs).

`FastRegTree` to to samo dla drzewa regresyjnego: `leaf_value[liść]` jest wyjściem drzewa
(`tree_.value[:, 0, 0]`), a `predict(X)` zwraca wartości `float64`. `fast_reg_trees(rf)`
korzysta z tego samego słownika co `fast_trees(rf)`.
