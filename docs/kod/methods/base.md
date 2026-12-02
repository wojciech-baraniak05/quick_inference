---
tags: [moduł, methods, rdzeń]
źródło: src/quick_inference/methods/base.py
aliases: [base.py]
---

# base — `src/quick_inference/methods/base.py`

> Opis: [[Opcje wspólne]] (kolejność drzew, reguła pary), [[Dodawanie metody]]

Wspólny interfejs metod inferencji: aliasy typów (patrz [[Słownik#Typy]]),
szybkie drzewa, klasy bazowe i pętle wczesnego stopu. Wszystkie metody klasyfikacyjne
dziedziczą stąd, regresyjne przez [[regression#RegressionMethod]].

## Stałe

| Nazwa | Wartość / rola |
|---|---|
| `NAME_SUFFIX` | przyrostki domyślnych nazw metod: parametr → {wartość: przyrostek}, np. `order`: `{"fixed": "", "shuffled": "_shuf", "random": "_rand"}`; też `rivals` (`_id`), `smooth_mode` (`_mass`), `prior_balance` (`_bal`), `interval` (`_cp`), `voting` (`_soft`), `calib` (`_val`), `ranking` (`_acc`, `_norank`), `rule` (`_norm`), `calibrate` (`_ncal`, `_nocal`) |
| `ORDERS` | `("fixed", "shuffled", "random")` |
| `CALIBS` | `("oob", "val")` |
| (multiclass) | przyrostek nie jest w `NAME_SUFFIX`, bo `k` jest dowolne: daje go [[#multiclass_suffix]] |
| `_FAST_TREES` | `WeakKeyDictionary` las → `(estimators_, lista FastTree)`; cache [[#_fast_trees]] |

## Walidacja parametrów

Wspólne sprawdzenia w konstruktorach metod. `owner` to nazwa klasy na początku komunikatu
(`type(self).__name__`).

### check_choice
```python
def check_choice(owner, param, value, allowed) -> None
```
`ValueError` „`{owner}: {param} must be one of {allowed}, got {value!r}`”. Używana dla
`order`, `multiclass`, `calib`, `smooth_mode`, `prior_balance`, `interval`, `voting`, `ranking`, `rule`.

### check_pi
```python
def check_pi(owner, pi, lower=0.0, param="pi") -> None
```
Poziom ufności z przedziału `(lower, 1]`: `lower = 0` w HYPER, MARGINPI, MARGINWC
i regresji, `0.5` w GLEE
(i dla `pi_glee` w [[own#Own]]).

### check_at_least
```python
def check_at_least(owner, param, value, minimum) -> None
```
`value >= minimum`, np. `min_votes ≥ 1`, `t_min ≥ 1`.

## Funkcje pomocnicze

### pi_tag
```python
def pi_tag(pi: float) -> str
```
Poziom ufności w procentach do nazw: `0.98 → "98"`, `0.995 → "99.5"`. Zaokrąglenie do
6 miejsc usuwa szum zmiennoprzecinkowy, format `:g` obcina zera. Używane w nazwach metod
(`IB_pi98`) i plików tablic ([[ib_pruning#table_path]]).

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

### forest_memo
```python
def forest_memo(rf, key, compute) -> V
```
Wynik `compute()` liczony **raz na las i klucz**, wspólny dla wszystkich metod tego lasu.
Słownik per las w `WeakKeyDictionary` (jak [[#_fast_trees]]): wpis znika razem z lasem,
a po ponownym uczeniu (nowe `rf.estimators_`) liczony jest od nowa. Klucz musi zawierać
wszystko, od czego wynik zależy poza samym lasem — dane przez [[#array_key]]. Wynik jest
oznaczany [[#readonly]], więc metoda nie może po cichu zmienić go innym metodom (próba
zapisu kończy się `ValueError`).

Korzystają z niej: predykcje out-of-bag ([[oob#oob_predictions]]) i na zbiorze
walidacyjnym ([[validation]]), ranking drzew MARGIN ([[margin#RankedVoting]]), tablice
progów HYPER / OWN ([[hyper#Hyper]]), ścieżki i poziom `pi_adj` metod regresyjnych
([[regression#SequentialRegression]], [[own_regression]]).

### method_params / params_json
```python
def method_params(method) -> dict
def params_json(method) -> str
```
`init_params` metody w postaci dla JSON (ścieżki → napis posix, skalary numpy → liczby,
krotki → listy, tablice, np. `IBPruning(threshold=...)`, → `None`) oraz ten słownik jako
JSON z posortowanymi kluczami: te same parametry dają zawsze ten sam napis. Kolumna `params`
pliku wyników ([[storage]]).

### array_key
```python
def array_key(*arrays) -> tuple
```
Odcisk tablic do klucza [[#forest_memo]]: dla każdej kształt, typ i skrót `blake2b`
(16 bajtów) jej bajtów. Dwie tablice o tej samej zawartości dają ten sam klucz, więc
klucz nie zależy od tożsamości obiektu.

### readonly
```python
def readonly(value) -> value
```
Ustawia `writeable = False` dla tablic numpy w `value` (także w krotkach i listach).

### check_multiclass / multiclass_k / top_k / multiclass_suffix
- `check_multiclass(owner, value)`: `"full"`, `"pair"` albo liczba całkowita `k >= 2`
  (`bool`, `0`, `1`, inne napisy → `ValueError`),
- `multiclass_k(multiclass)`: `k` z ustawienia (`"pair"` → 2, `"full"` → `None`),
- `top_k(multiclass, l)`: liczba klas tablicy dla lasu o `l` klasach: `None` dla `"full"`,
  inaczej `min(k, l)`,
- `multiclass_suffix(multiclass)`: `""` dla `"full"`, inaczej `_top{k}` z ustawionym `k`
  (także `"pair"` → `_top2`); nie zależy od `l`, więc metoda ma tę samą nazwę na każdym zbiorze.

### top_votes
`top_votes(votes, k)`: `k` największych liczb głosów każdego wiersza, malejąco `(n, k)`;
przy `k < l` najpierw `np.partition`, potem sortowanie tylko `k` kolumn.

### stop_top
```python
def stop_top(votes: IntArray, threshold: IntArray, k: int) -> BoolArray
```
Reguła „lider i `k − 1` najsilniejszych rywali” dla macierzy `(n, l)`: stop, gdy
`t_1 >= threshold[t_2, …, t_k]` (rywale malejąco, pozostałe klasy pominięte). Dla `k = 2`
szybka ścieżka `np.partition(votes, -2)` (bez sortowania); dla `k = l` to pełna reguła IB.
Używana przez [[ib_pruning#IBPruning]].

### stop_top_one
[[#stop_top]] dla jednej próbki `(l,)` — przez `np.sort`, szybsze dla małych wektorów.

### stop_pair / stop_pair_one
[[#stop_top]] / [[#stop_top_one]] z `k = 2`: reguła „lider kontra druga klasa” dla
[[glee#Glee]] i reguły GLEE w [[own#Own]].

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
Wejście musi być już `float32` o dobrym kształcie (sprawdza to [[#_X32]]).

#### FastTree.predict_proba
`leaf_proba[apply(X)]`, kształt `(n, l)`: prawdopodobieństwa klas drzewa (soft voting).
Używa jej [[glee#Glee]] z `voting="soft"`.

### FastRegTree
Jak [[#FastTree]], ale `leaf_value = tree_.value[:, 0, 0]` (wartość liścia),
`predict` zwraca `float64`.

### InferenceMethod
Klasa bazowa. Atrybuty klasy: `name`, `task = "classification"`, `pi = None`,
`delta = None`. Po `fit`: `rf`, `trees`, `classes`, `T`, `l`, `n_features`.

#### InferenceMethod — konstruktor
`name` podane → ta nazwa; `name=None` → [[#_default_name]]. Podklasy zapisują więc swoje
parametry **przed** `super().__init__`, bo domyślna nazwa jest z nich składana.

#### `__new__` i init_params
`__new__` wiąże argumenty wywołania z sygnaturą `__init__` klasy (`inspect.signature`,
`apply_defaults`) i zapisuje je w `init_params` — bez `name`, z wartościami domyślnymi.
Podklasa nic nie musi robić, a parametry są znane niezależnie od tego, czy nazwa jest
domyślna, czy nadana ręcznie. Gdy wiązanie się nie uda (np. `pickle` woła `__new__` bez
argumentów), `init_params = {}`, a `pickle` odtwarza je potem ze stanu obiektu.

#### _default_name
Domyślnie atrybut klasy `name` (np. `full_voting`). Metody z parametrami nadpisują ją
i składają nazwę z przedrostka, `pi_tag` i przyrostków [[#_suffix]], np. [[hyper#Hyper]]
→ `HYPER_pi99_top2_rand`.

#### _suffix
`_suffix(*params) -> str`: przyrostki z `NAME_SUFFIX` dla wartości podanych atrybutów,
w tej kolejności, np. `self._suffix("multiclass", "order")`.

#### InferenceMethod.fit
```python
fit(rf, X_train=None, y_train=None, X_val=None, y_val=None) -> Self
```
Sprawdza, że las ma `classes_` (czyli jest klasyfikacyjny), pobiera [[#fast_trees]],
ustawia `classes`, `T`, `l`, `n_features`. Dane uczące / walidacyjne ignoruje — biorą je
podklasy, które się kalibrują.

#### _X32
Konwersja [[#to_float32]] + sprawdzenie `X.ndim == 2` i `X.shape[1] == n_features`.
Robione raz na wywołanie predykcji, bo `FastTree` niczego nie waliduje.

#### predict_batch / predict_one
Abstrakcyjne (`NotImplementedError`). Kontrakt: `predict_batch(X) -> (y_pred, n_used)`,
`predict_one(x) -> (etykieta, n_used)` dla `x` o kształcie `(1, n_cech)`.

#### predict_votes_batch / predict_votes_one
Klasyfikacja: `predict_votes_batch(X) -> (y_pred, n_used, votes)` i
`predict_votes_one(x) -> (etykieta, n_used, votes (l,))` — predykcje razem z głosami
odpytanych drzew `(n, l)`, z których metoda je wzięła (soft voting: sumy prawdopodobieństw
w [[glee#Glee]] z `voting="soft"`, średnie prawdopodobieństw w [[voting#SklearnRF]]). To ten sam
przebieg co `predict_*` (one tylko odrzucają głosy), więc [[runner#ForestMethods.run]] mierzy
czas tego wywołania, a rozkład głosów liczy z jego wyniku poza pomiarem
([[#proba_from_votes]]) — bez drugiego przebiegu. `FixedVoting` i `SequentialPruning`
implementują je na wspólnych pętlach `_votes_batch` / `_votes_one`. Regresja ich nie ma.

#### proba_from_votes
`proba_from_votes(votes, n_used)`: rozkład głosów z wyniku `predict_votes_*` —
`votes / n_used` (wiersze `(n, l)` z `n_used (n,)` albo jedna próbka `(l,)` z liczbą).
[[voting#SklearnRF]] zwraca `votes` bez zmian (średnia prawdopodobieństw to już rozkład).

#### predict_proba_batch
`predict_proba_batch(X) -> (n, l)`: rozkład głosów drzew odpytanych dla każdej próbki
(kolumny w kolejności `classes`, argmax = `predict_batch`): `proba_from_votes(votes,
n_used)` z wyniku `predict_votes_batch(X)`. **Tylko do metryk** opartych na
prawdopodobieństwach. `FixedVoting`: głosy / `len(voters)`; `SequentialPruning`: głosy /
`n_used`; [[voting#SklearnRF]]: średnia prawdopodobieństw drzew (= `rf.predict_proba`).
Regresja jej nie ma.

#### predict_proba_one
`predict_proba_one(x) -> (l,)`: to samo dla jednej próbki, z tą samą pętlą co
`predict_one`, więc zużywa generator kolejności tak samo jak `predict_one`.
(`predict_proba_batch` losuje permutacje inaczej niż seria `predict_one`, więc dla losowej
kolejności nie jest jej odpowiednikiem.) Benchmark z niej nie korzysta: bierze głosy
z mierzonego `predict_votes_one`.

#### `__repr__`
`NazwaKlasy(name='…')`.

### FixedVoting
Hard voting **stałej** listy drzew `self.voters` (ta sama dla każdej próbki).
Baza dla [[voting#FullVoting]] i [[margin#RankedVoting]] (MARGIN, MARGINPI, MARGINWC).

#### FixedVoting.fit
`super().fit(rf)`, `voters = trees` (wszystkie drzewa).

#### FixedVoting.predict_batch
Macierz głosów `(n, l)`; każde drzewo z `voters` dodaje 1 w kolumnie swojej klasy
(`votes[rows, tree.predict(X)] += 1`). Wynik: `classes[argmax]` (remis → niższy indeks
klasy), `n_used = len(voters)` dla wszystkich. Liczone przez `predict_votes_batch`, który
zwraca też głosy.

#### FixedVoting.predict_one
To samo dla jednej próbki, wektor głosów `(l,)` (`predict_votes_one`).

### TreeOrder
Kolejność odpytywania drzew przy wczesnym stopie, wspólna dla [[#SequentialPruning]]
i [[regression#SequentialRegression]] (mixin bez własnego `__init__`):
- `fixed` — kolejność lasu,
- `shuffled` — jedna losowa permutacja lasu dla wszystkich próbek, ustalana w `fit`,
- `random` — osobna losowa kolejność dla każdej próbki.

#### _set_order
Wołana w konstruktorze: waliduje `order` ([[#check_choice]]), zapisuje `order` i `seed`.

#### _init_order
Wołana w `fit` po ustawieniu `trees` i `T`: tworzy `rng = default_rng(seed)`; dla
`shuffled` permutuje **własną kopię** listy drzew (lista ze wspólnego cache nie jest
modyfikowana). Na końcu zapamiętuje stan generatora w `_rng_start` (dla [[#reset_rng]]).

#### reset_rng
Przywraca stan generatora zaraz po `fit` (`_rng_start`), także przy `seed = None`:
następna predykcja losuje te same permutacje co pierwsza po `fit`.
[[runner#ForestMethods.run]] woła ją przed każdym mierzonym wywołaniem, więc w benchmarku
wyniki `random` nie zależą od `n_repeats` ani od kolejności scenariuszy.

#### _trees_for_one
Drzewa dla jednej próbki w `predict_one`: dla `random` nowa permutacja, inaczej `trees`.

#### _random_orders
`perm[i, k]` = drzewo, które próbka `i` pyta w kroku `k` (`rng.permuted` wierszami, typ
`min_scalar_type(T)` oszczędza pamięć).

#### _ask_trees
```python
def _ask_trees(self, X, samples, tree_ids, proba=False) -> Iterator[(grupa, predykcje)]
```
Próbka `samples[i]` pyta drzewo `tree_ids[i]`. Próbki są sortowane po numerze drzewa
i dzielone na grupy — każde drzewo dostaje **jedno** wywołanie `predict` dla swojej grupy
(`proba=True`: `predict_proba`, macierz `(grupa, l)`).

### SequentialPruning
Wczesny stop: drzewa głosują po kolei, aż reguła stopu podklasy (`_stop_batch`) uzna wynik
za pewny. Baza dla [[ib_pruning#IBPruning]], [[hyper#Hyper]], [[glee#Glee]]. Kolejność
drzew: [[#TreeOrder]].

#### SequentialPruning — konstruktor
[[#_set_order]], potem nazwa ([[#InferenceMethod — konstruktor]]).

#### SequentialPruning.fit
`super().fit(rf)`, [[#_init_order]].

#### _stop_batch
Abstrakcyjna: maska `(n,)` próbek, które mogą przestać głosować, dla głosów `(n, l)`.

#### _stop_one
Domyślnie `_stop_batch(votes[None, :])[0]`; podklasy podają szybszą wersję skalarną.

#### SequentialPruning.predict_batch
Dla `random` → [[#_votes_batch_random]]. Inaczej:
1. `votes (n, l)` zera, `n_used = T`, `active` = wszystkie próbki, `X_active = X`.
2. Dla kolejnych drzew `k`: głos tylko dla aktywnych próbek, potem `_stop_batch` na ich
   głosach.
3. Próbki z `stop` dostają `n_used = k + 1` i wypadają z `active`. Cechy `X_active`
   są kopiowane **tylko wtedy, gdy ktoś odpadł**.
4. Koniec, gdy nie ma aktywnych albo skończyły się drzewa. Wynik: `classes[argmax]`.

#### _votes_batch_random
Kolejność losowa per próbka:
1. `perm` z [[#_random_orders]].
2. W kroku `k` aktywne próbki pytają drzewa `perm[active, k]` przez [[#_ask_trees]].
3. Dalej jak w wersji `fixed`: `_stop_batch`, aktualizacja `n_used` i `active`.

#### SequentialPruning.predict_one
Głosy `(l,)`, drzewa z [[#_trees_for_one]]. Pętla po drzewach z `_stop_one` po każdym
głosie. Zwraca `(classes[argmax], k + 1)`.

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### Typy i kontrakt metody

Aliasy typów zdefiniowane na górze `base.py` i używane w całym kodzie:

| Alias | Co oznacza |
|---|---|
| `Features` | cechy w formacie drzew scikit-learn: `float32`, kształt `(n, n_cech)` |
| `IntArray` | tablica liczb całkowitych: głosy `(n, l)`, indeksy klas, liczby drzew, progi |
| `FloatArray` | tablica `float64` (a priori, marginesy, czasy) |
| `BoolArray` | maska logiczna |
| `Labels` | etykiety klas w typie `rf.classes_` (dowolny dtype) |
| `Prediction` | `(y_pred, n_used)`: etykiety i liczba odpytanych drzew dla każdej próbki |
| `Order` | `"fixed"`, `"shuffled"` albo `"random"` ([[#Pętle wczesnego stopu (SequentialPruning)|Pętle wczesnego stopu (SequentialPruning)]]) |
| `Multiclass` | `"full"`, `"pair"` albo liczba `k >= 2`: tablica dla wszystkich klas albo dla lidera i `k − 1` najsilniejszych rywali (`"pair"` = 2) |
| `Calib` | `"oob"` albo `"val"`: na czym kalibrują się HYPER, metody własne i MARGIN ([[oob#Szczegóły implementacji|oob: Szczegóły implementacji]]) |
| `Task` | `"classification"` albo `"regression"` |
| `Forest` | `RandomForestClassifier` albo `RandomForestRegressor` |

Inne aliasy są przy kodzie, który ich używa: `Ranking`, `Rule` (`margin.py`),
`SmoothMode`, `PriorBalance` (`hyper.py`), `Interval` (`glee.py`), `CalibMode`
(`calibration.py`), `MethodSpec` (`registry.py`), `Votes` (`methods/ib_pruning.py`);
w benchmarku `Mode` i `ModeResult` ([[runner]]).

**Kontrakt `InferenceMethod`:**

```
fit(rf, X_train=None, y_train=None, X_val=None, y_val=None) -> self
predict_batch(X) -> (y_pred, n_used)     X: (n, n_cech)
predict_one(x)   -> (y, n_used)          x: (1, n_cech), jedna próbka
```

- `n_used` to liczba drzew odpytanych dla danej próbki.
- `fit` wiąże metodę z lasem i ustawia `rf`, `trees`, `classes`, `T`, `l`, `n_features`.
  `X_train` i `y_train` (dane, na których uczono las) oraz `X_val` i `y_val` (zbiór
  walidacyjny, którego las nie widział; `None`, gdy go nie ma) dostaje każda metoda, ale
  używają ich tylko te, które coś z nich szacują: `Hyper` potrzebuje `X_train` (z
  `calib="val"`: `X_val`), metody MARGIN (`MarginEarlyStop`, `MarginPi`, `MarginWorstCase`)
  `X_train` i `y_train` (z `calib="val"`: `X_val` i `y_val`), a `SequentialRegression`
  `X_train` (kalibracja `"oob"`) i `y_train` (`delta_std`).
- `pi` jest atrybutem klasy bazowej o wartości `None`. Metody z poziomem ufności (IB,
  HYPER, GLEE) ustawiają go w konstruktorze, a benchmark po tym atrybucie rozpoznaje,
  które metody sprawdzać względem `pi`.
- `task` (`"classification"`, w klasach z [[regression#Szczegóły implementacji|regression: Szczegóły implementacji]] `"regression"`) mówi, do jakiego lasu
  metoda pasuje. `fit` metody klasyfikacyjnej na lesie regresyjnym (i odwrotnie) zgłasza
  `ValueError`. `delta` to tolerancja metod regresyjnych, `None` dla pozostałych.
- Drzewa głosują **indeksem klasy** (`0..l-1`), nie etykietą: `RandomForestClassifier`
  koduje `y` wewnętrznie. Zamiana na etykietę to `self.classes[votes.argmax()]` na końcu
  predykcji. Remis rozstrzyga `argmax`, czyli wygrywa klasa o niższym indeksie.

**Dwie klasy pośrednie**, żeby nowa metoda nie pisała własnych pętli:

- `FixedVoting`: hard voting stałej listy drzew `self.voters`, tej samej dla każdej
  próbki. Po `fit` są to wszystkie drzewa (`FullVoting`). Podklasa może w swoim `fit`
  wybrać podzbiór i kolejność (metody MARGIN przez `RankedVoting`).
- `SequentialPruning`: drzewa głosują po kolei, a próbka kończy, gdy reguła stopu uzna
  wynik za pewny. Podklasa podaje tylko `_stop_batch(votes) -> maska (n,)` dla `votes`
  o kształcie `(n, l)`. Opcjonalnie może podać szybszą wersję skalarną `_stop_one(votes)`
  dla `votes` o kształcie `(l,)`; domyślna woła `_stop_batch` na jednym wierszu.

Żeby metodę dało się wybrać w `config.toml`, trzeba ją dopisać do `METHOD_TYPES`
w `src/quick_inference/methods/registry.py` ([[registry#Szczegóły implementacji|registry: Szczegóły implementacji]]).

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
([[voting#SklearnRF]]).

`FastRegTree` to to samo dla drzewa regresyjnego: `leaf_value[liść]` jest wyjściem drzewa
(`tree_.value[:, 0, 0]`), a `predict(X)` zwraca wartości `float64`. `fast_reg_trees(rf)`
korzysta z tego samego słownika co `fast_trees(rf)`.

### Pętle wczesnego stopu (SequentialPruning)

#### Batch, kolejność fixed

```
active   = indeksy próbek jeszcze niezdecydowanych
X_active = ich cechy (X[active])
dla każdego drzewa k:
    dodaj głosy drzewa dla aktywnych próbek
    stop = reguła stopu dla ich głosów
    n_used[te, które stanęły] = k + 1
    usuń je z active i z X_active
```

`n_used` startuje od `T`, więc próbki, które nie stanęły do końca, mają `T`. `X_active` jest
kopiowane tylko wtedy, gdy jakaś próbka odpadła, a nie przy każdym drzewie.

W batchu każde drzewo trzeba wywołać, dopóki choć jedna próbka jest aktywna. Zysk bierze
się z tego, że kolejne drzewa dostają coraz mniej próbek.

#### Batch, kolejność random

Każda próbka dostaje własną losową permutację drzew: `perm[i, k]` to drzewo, które próbka
`i` pyta w kroku `k`. W jednym kroku różne próbki pytają różne drzewa, więc nie da się
ich obsłużyć jednym wywołaniem. Kod sortuje aktywne próbki po numerze drzewa i dzieli je
na grupy pytające to samo drzewo; każda grupa to jedno wywołanie `predict`.

Koszty, o których warto wiedzieć:

- liczba wywołań drzew na krok rośnie do `T` (zamiast 1), więc ten tryb jest wyraźnie
  wolniejszy od `fixed`,
- macierz `perm` ma `n × T` elementów (typ dobrany do `T`, dla 501 drzew 2 bajty na
  element) i jest kopiowana przy losowaniu: ok. 2 kB na próbkę przy 501 drzewach.

#### Online

`predict_one` pyta drzewa po kolei i po każdym głosie woła `_stop_one`. Przy
`order = "random"` losuje jedną permutację drzew na próbkę.

#### Generator losowy

`self.rng` jest tworzony od nowa w `fit()` z `seed`. Jest jeden na metodę i zużywany
przez kolejne wywołania predykcji, więc poza benchmarkiem wyniki w kolejności `random`
zależą od tego, ile predykcji wykonano wcześniej. Benchmark tego nie ma: od 2026-12-02
[[runner#ForestMethods.run]] przed każdym pomiarem woła [[#reset_rng]], więc każde powtórzenie
i każdy scenariusz zaczyna od stanu po `fit` (wcześniej wynik zależał od `n_repeats`
i od kolejności scenariuszy). Batch i online losują permutacje inaczej (macierz `(n, T)`
wobec jednej permutacji na wywołanie), więc ta sama próbka ma w nich różną kolejność.

#### Kolejność shuffled

Jedna losowa permutacja lasu, wylosowana w `fit()` z `seed` i wspólna dla wszystkich
próbek: `self.trees` staje się nową listą w tej kolejności (lista z `fast_trees(rf)`,
dzielona z innymi metodami, zostaje bez zmian). Predykcja idzie potem tymi samymi pętlami
co `fixed`, więc nie ma kosztów z [[#Batch, kolejność random|Batch, kolejność random]], a wynik nie zależy od liczby wcześniejszych
predykcji. To kolejność z dokumentu projektu („losowa permutacja zespołu przy ustalonym
ziarnie”). Kalibracja na danych out-of-bag albo walidacyjnych (HYPER, metody własne) nie
zależy od kolejności.

Kolejność wybiera parametr `order` (z opcjonalnym `seed`) w IB, HYPER, GLEE, metodach
własnych i metodach regresyjnych. Obsługę kolejności (walidacja, `rng`, permutacja dla
`shuffled`, grupowanie próbek po drzewie dla `random`) daje mixin `TreeOrder` z `base.py`,
wspólny dla `SequentialPruning` i `SequentialRegression`. Domyślne nazwy dostają
przyrostek `_shuf` albo `_rand` (`NAME_SUFFIX`). Domyślnie jest to `fixed` z `seed = None`; wyjątkiem jest klasyfikacyjny
GLEE (`random`, `seed = 0`, [[glee#Reguła|glee: Reguła]]).

#### Reguła dla lidera i k − 1 rywali

Dokument projektu rozszerza metody na wiele klas przez porównanie klasy prowadzącej
z drugą w kolejności na **tablicach binarnych**; `multiclass = k` uogólnia to na `k`
klas: warunek sprawdza `(t_1, …, t_k)` — `k` największych liczb głosów, a tablica dla `k`
klas zakłada, że pozostałe `T - t_1 - … - t_k` głosów trafi do tych klas (nie mniej, niż
zostało naprawdę). `stop_top(votes, threshold, k)` w `base.py` czyta
`threshold[t_2, …, t_k]` = najmniejsze `t_1`, przy którym wolno przerwać. To przybliżenie:
nie uwzględnia, że wygrać może jeszcze klasa dalsza niż `k`-ta; większe `k` jest
ostrożniejsze, `k = l` to reguła pełna.

- GLEE działa tak od początku z `k = 2` ([[glee#Reguła|glee: Reguła]]),
- IB pruning i HYPER (oraz metoda własna) mają parametr `multiclass`: `"full"` (domyślnie)
  to dotychczasowa tablica dla wszystkich klas naraz, `k` to reguła `k` klas
  (`"pair"` = 2; [[ib_pruning#multiclass = k|ib_pruning: multiclass = k]] i [[hyper#multiclass = k — lider i k − 1 najsilniejszych rywali|hyper: multiclass = k — lider i k − 1 najsilniejszych rywali]]).
  Domyślne nazwy dostają przyrostek `_top{k}`.
