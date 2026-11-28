---
tags: [moduł, methods, rdzeń]
źródło: src/methods/base.py
aliases: [base.py]
---

# base — `src/methods/base.py`

Wspólny interfejs metod inferencji: aliasy typów (patrz [[Słownik#Typy]]),
szybkie drzewa, klasy bazowe i pętle wczesnego stopu. Wszystkie metody klasyfikacyjne
dziedziczą stąd, regresyjne przez [[regression#RegressionMethod]].

## Stałe

| Nazwa | Wartość / rola |
|---|---|
| `ORDER_SUFFIX` | `{"fixed": "", "shuffled": "_shuf", "random": "_rand"}` — przyrostki nazw metod |
| `CALIB_SUFFIX` | `{"oob": "", "val": "_val"}` |
| `MULTICLASS_SUFFIX` | `{"full": "", "pair": "_pair"}` |
| `ORDERS` | `("fixed", "shuffled", "random")` |
| `MULTICLASS` | `("full", "pair")` |
| `CALIBS` | `("oob", "val")` |
| `_FAST_TREES` | `WeakKeyDictionary` las → `(estimators_, lista FastTree)`; cache [[#_fast_trees]] |

## Walidacja parametrów

Wspólne sprawdzenia w konstruktorach metod. `owner` to nazwa klasy na początku komunikatu
(`type(self).__name__`).

### check_choice
```python
def check_choice(owner, param, value, allowed) -> None
```
`ValueError` „`{owner}: {param} must be one of {allowed}, got {value!r}`”. Używana dla
`order`, `multiclass`, `calib`, `smooth_mode`, `ranking`.

### check_pi
```python
def check_pi(owner, pi, lower=0.0, param="pi") -> None
```
Poziom ufności z przedziału `(lower, 1]`: `lower = 0` w HYPER i regresji, `0.5` w GLEE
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

### stop_pair
```python
def stop_pair(votes: IntArray, threshold: IntArray) -> BoolArray
```
Reguła „lider kontra druga klasa” dla macierzy `(n, l)`: `np.partition(votes, -2)`
ustawia w dwóch ostatnich kolumnach `t_2` i `t_1` (bez pełnego sortowania); stop, gdy
`t_1 >= threshold[t_2]`. Używana przez [[glee#Glee]] i [[ib_pruning#IBPruning]] z
`multiclass="pair"`.

### stop_pair_one
```python
def stop_pair_one(votes: IntArray, threshold: IntArray) -> bool
```
[[#stop_pair]] dla jednej próbki `(l,)` — przez `np.sort`, szybsze dla małych wektorów.

## Klasy

### FastTree
Jedno drzewo klasyfikacyjne bez narzutu walidacji `tree.predict` (`__slots__`).

#### FastTree — konstruktor
Bierze `estimator.tree_`, odrzuca drzewa wielowyjściowe. Zapamiętuje:
- `apply` — metoda `tree_.apply` (próbki → indeksy liści),
- `leaf_class = tree_.value[:, 0, :].argmax(axis=1)` — klasa większościowa każdego węzła.

#### FastTree.predict
`leaf_class[apply(X)]` — **indeksy** klas (pozycje w `rf.classes_`), nie etykiety.
Wejście musi być już `float32` o dobrym kształcie (sprawdza to [[#_X32]]).

### FastRegTree
Jak [[#FastTree]], ale `leaf_value = tree_.value[:, 0, 0]` (wartość liścia),
`predict` zwraca `float64`.

### InferenceMethod
Klasa bazowa. Atrybuty klasy: `name`, `task = "classification"`, `pi = None`,
`delta = None`. Po `fit`: `rf`, `trees`, `classes`, `T`, `l`, `n_features`.

#### InferenceMethod — konstruktor
`name` podane → ta nazwa; `name=None` → [[#_default_name]]. Podklasy zapisują więc swoje
parametry **przed** `super().__init__`, bo domyślna nazwa jest z nich składana.

#### _default_name
Domyślnie atrybut klasy `name` (np. `full_voting`). Metody z parametrami nadpisują ją
i składają nazwę z przedrostka, `pi_tag` i przyrostków (`MULTICLASS_SUFFIX`,
`CALIB_SUFFIX`, `ORDER_SUFFIX`, …), np. [[hyper#Hyper]] → `HYPER_pi99_pair_rand`.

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

#### predict_proba_batch
`predict_proba_batch(X) -> (n, l)`: rozkład głosów drzew odpytanych dla każdej próbki
(kolumny w kolejności `classes`, argmax = `predict_batch`). **Tylko do metryk** opartych na
prawdopodobieństwach: [[forest_methods#run]] woła ją osobno, po pomiarze czasu, który
obejmuje wyłącznie twarde predykcje. `FixedVoting`: głosy / `len(voters)`;
`SequentialPruning`: głosy / `n_used` (wspólna pętla `_votes_batch`, z której korzysta też
`predict_batch`); [[voting#SklearnRF]]: `rf.predict_proba`. Regresja jej nie ma.

#### predict_proba_one
`predict_proba_one(x) -> (l,)`: to samo dla jednej próbki, z tą samą pętlą co `predict_one`
(`_votes_one` w `FixedVoting` i `SequentialPruning`), więc zużywa generator kolejności tak
samo jak `predict_one`. [[forest_methods#run]] woła ją w drugim, niemierzonym przebiegu
scenariusza `online`, po odtworzeniu stanu generatora: rozkład dotyczy tych samych drzew
co zapisane predykcje. (`predict_proba_batch` losuje permutacje inaczej, więc dla
`online` z losową kolejnością dałby inne drzewa.)

#### `__repr__`
`NazwaKlasy(name='…')`.

### FixedVoting
Hard voting **stałej** listy drzew `self.voters` (ta sama dla każdej próbki).
Baza dla [[voting#FullVoting]] i [[margin#MarginEarlyStop]].

#### FixedVoting.fit
`super().fit(rf)`, `voters = trees` (wszystkie drzewa).

#### FixedVoting.predict_batch
Macierz głosów `(n, l)`; każde drzewo z `voters` dodaje 1 w kolumnie swojej klasy
(`votes[rows, tree.predict(X)] += 1`). Wynik: `classes[argmax]` (remis → niższy indeks
klasy), `n_used = len(voters)` dla wszystkich.

#### FixedVoting.predict_one
To samo dla jednej próbki, wektor głosów `(l,)`.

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
modyfikowana).

#### _trees_for_one
Drzewa dla jednej próbki w `predict_one`: dla `random` nowa permutacja, inaczej `trees`.

#### _random_orders
`perm[i, k]` = drzewo, które próbka `i` pyta w kroku `k` (`rng.permuted` wierszami, typ
`min_scalar_type(T)` oszczędza pamięć).

#### _ask_trees
```python
def _ask_trees(self, X, samples, tree_ids) -> Iterator[(grupa, predykcje)]
```
Próbka `samples[i]` pyta drzewo `tree_ids[i]`. Próbki są sortowane po numerze drzewa
i dzielone na grupy — każde drzewo dostaje **jedno** wywołanie `predict` dla swojej grupy.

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
