---
tags: [moduł, methods, rdzeń]
źródło: src/quick_inference/base.py
aliases: [base.py]
---

# base — `src/quick_inference/base.py`

> Opis: [[Opcje wspólne]] (kolejność drzew, reguła pary), [[Dodawanie metody]]

Wspólny interfejs metod inferencji: klasy bazowe (`InferenceMethod`, `RegressionMethod`,
`FixedVoting`, `SequentialPruning`), kolejność drzew (`TreeOrder`) i reguła stopu lidera
z rywalami (`stop_top`). Aliasy typów są w [[types]], walidacja parametrów w [[params]],
szybkie drzewa w [[trees]], wyniki wspólne dla lasu w [[memo]].

## Funkcje pomocnicze

### method_params / params_json
```python
def method_params(method) -> dict
def params_json(method) -> str
```
`init_params` metody w postaci dla JSON (ścieżki → napis posix, skalary numpy → liczby,
krotki → listy, tablice, np. `IBPruning(threshold=...)`, → `None`) oraz ten słownik jako
JSON z posortowanymi kluczami: te same parametry dają zawsze ten sam napis. Kolumna `params`
pliku wyników ([[storage]]).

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

## Klasy

### FitData
Zamrożony `dataclass` z danymi, które [[#InferenceMethod.fit]] przekazuje do [[#_fit]]:
`X_train`, `y_train` (dane, na których uczono las) i `X_val`, `y_val` (zbiór walidacyjny,
którego las nie widział; `None`, gdy go nie ma). Metoda bierze z niego tylko to, czego
potrzebuje:

| metoda | zwraca | brak → `ValueError` |
|---|---|---|
| `train(owner, purpose, hint="")` | `X_train` | `the forest's training data X_train` |
| `labelled_train(owner, purpose)` | `(X_train, y_train)` | `the forest's labelled training data X_train, y_train` |
| `train_target(owner, purpose)` | `y_train` | `y_train` |
| `val(owner, purpose)` | `X_val` | `a validation set X_val` |
| `labelled_val(owner, purpose)` | `(X_val, y_val)` | `a labelled validation set X_val, y_val` |

Komunikat ma jedną postać dla wszystkich metod: `{owner}: {purpose} needs {czego brakuje}
in fit(rf, X_train, y_train, X_val, y_val){hint}`, np. `HYPER_pi98_val: calib='val' needs
a validation set X_val in fit(...)`. Wcześniej każda metoda pisała go po swojemu.

### InferenceMethod
Część wspólna metod obu zadań. Atrybuty klasy: `name`, `pi = None`, `delta = None`; `task`
ustawiają klasy zadań ([[#ClassificationMethod]], [[#RegressionMethod]]), z których
dziedziczą wszystkie metody. Po `fit`: `rf`, `trees`, `T`, `n_features` (klasyfikacja
także `classes`, `l`).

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

#### SUFFIXES
`SUFFIXES: ClassVar[dict[str, Suffix]]` ([[types#Aliasy|Suffix]]): przyrostki domyślnej
nazwy dla parametrów **tej** klasy, parametr → `{wartość: przyrostek}` albo funkcja wartości
(`multiclass`: [[params#multiclass_suffix]]); wartość domyślna daje `""`. Każda klasa podaje
tylko swoje opcje, np. `TreeOrder` — `order` (`_shuf`, `_rand`), [[hyper#Hyper]] —
`multiclass`, `rivals`, `smooth_mode`, `prior_balance`, `calib`, [[margin#RankedVoting]] —
`ranking`, `calib`; tablice wspólne dla kilku rodzin leżą przy typie opcji
(`CALIB_SUFFIX` w [[types]]). Do 2026-12-06 była jedna globalna tablica `NAME_SUFFIX`
w `params.py` z opcjami wszystkich metod.

#### _suffix
`_suffix(*params) -> str`: przyrostki wartości podanych atrybutów, w tej kolejności, np.
`self._suffix("multiclass", "order")`. Tablicę parametru bierze `_suffix_of` z `SUFFIXES`
najbliższej klasy w MRO, która go podaje (podklasa może więc zmienić przyrostki rodzica);
parametr bez tablicy → `KeyError`.

#### InferenceMethod.fit
```python
fit(rf, X_train=None, y_train=None, X_val=None, y_val=None) -> Self
```
Metoda szablonowa, której podklasy nie nadpisują: [[#_bind_forest]] klasy zadania (sprawdza
rodzaj lasu i wiąże z nim metodę), potem [[#_fit]] z [[#FitData]]`(X_train, y_train, X_val,
y_val)`, na końcu `return self`.

#### _bind_forest
Hak klas zadań ([[#ClassificationMethod._bind_forest]], [[#RegressionMethod._bind_forest]]):
las złego rodzaju → `ValueError`, inaczej [[#_bind]] z szybkimi drzewami.

#### _fit
`_fit(data: FitData) -> None`: przygotowanie pod związany las (kalibracja, tablice
progów). Podklasa woła `super()._fit(data)` na początku, a dane bierze przez metody
[[#FitData]]; domyślnie nic.

#### _bind
`_bind(rf, trees)`: ustawia `rf`, `trees`, `T = len(trees)` i `n_features`. Woła go `fit`
klasy zadania z [[trees#fast_trees]] albo [[trees#fast_reg_trees]].

#### _X32
Konwersja [[trees#to_float32]] + sprawdzenie `X.ndim == 2` i `X.shape[1] == n_features`.
Robione raz na wywołanie predykcji (w `predict_*` klas zadań, przed hakiem podklasy), bo
`FastTree` niczego nie waliduje.

#### predict_batch / predict_one
Kontrakt: `predict_batch(X) -> (y_pred, n_used)`, `predict_one(x) -> (y, n_used)` dla `x`
o kształcie `(1, n_cech)`. Implementują je klasy zadań, wołając hak podklasy na `_X32(X)`.

#### `__repr__`
`NazwaKlasy(name='…')`.

### ClassificationMethod
Metoda dla lasu klasyfikacyjnego (`task = "classification"`). Podklasa podaje **tylko**
[[#_votes_batch / _votes_one]]; wszystkie publiczne metody predykcji są liczone z nich tutaj.
Baza [[#FixedVoting]], [[#SequentialPruning]] i [[reference#SklearnRF]].

#### ClassificationMethod._bind_forest
Sprawdza, że las ma `classes_` (czyli jest klasyfikacyjny), [[#_bind]] z
[[trees#fast_trees]], ustawia `classes` i `l`. Las losowy albo `BaggingClassifier`
(członkowie [[trees#FastNet]]).

#### ClassificationMethod._require_trees
`ValueError`, gdy członkowie zespołu nie są `FastTree` (bagging modeli liniowych / MLP).
Wołają ją w `_fit` warianty soft votingu, które czytają rozkłady klas liści:
[[glee#Glee]] i [[softmax]] z `voting="soft"` oraz [[reference#SklearnRF]]. Benchmark
pomija wtedy metodę z ostrzeżeniem ([[run#BenchmarkRun]] `fit_methods`).

#### _votes_batch / _votes_one
Haki podklasy, na cechach po [[#_X32]]: `_votes_batch(X) -> (votes (n, l), n_used (n,))`
i `_votes_one(x) -> (votes (l,), n_used)`. `votes` to głosy drzew, z których metoda bierze
predykcję: liczby głosów albo, przy soft votingu, sumy prawdopodobieństw ([[glee#Glee]]
z `voting="soft"`) lub ich średnie ([[reference#SklearnRF]]). Predykcją jest zawsze
etykieta `argmax` głosów (remis → niższy indeks klasy).

#### predict_votes_batch
`predict_votes_batch(X) -> (y_pred, n_used, votes)`: `classes[votes.argmax(axis=1)]` z
[[#_votes_batch / _votes_one|_votes_batch]], razem z głosami. To ten sam przebieg co
`predict_batch` (ono tylko odrzuca głosy), więc [[measure#ForestMethods.run]] mierzy czas tego
wywołania, a rozkład głosów liczy z jego wyniku poza pomiarem ([[#proba_from_votes]]) — bez
drugiego przebiegu.

#### predict_votes_one
`predict_votes_one(x) -> (etykieta, n_used, votes (l,))`: to samo dla jednej próbki
z `_votes_one`.

#### proba_from_votes
`proba_from_votes(votes, n_used)`: rozkład głosów z wyniku `predict_votes_*` —
`votes / n_used` (wiersze `(n, l)` z `n_used (n,)` albo jedna próbka `(l,)` z liczbą).
[[reference#SklearnRF]] zwraca `votes` bez zmian (średnia prawdopodobieństw to już rozkład).

#### predict_proba_batch
`predict_proba_batch(X) -> (n, l)`: rozkład głosów drzew odpytanych dla każdej próbki
(kolumny w kolejności `classes`, argmax = `predict_batch`): `proba_from_votes(votes,
n_used)` z wyniku `predict_votes_batch(X)`. **Tylko do metryk** opartych na
prawdopodobieństwach. `FixedVoting`: głosy / `len(voters)`; `SequentialPruning`: głosy /
`n_used`; [[reference#SklearnRF]]: średnia prawdopodobieństw drzew (= `rf.predict_proba`).

#### predict_proba_one
`predict_proba_one(x) -> (l,)`: to samo dla jednej próbki, z tą samą pętlą co
`predict_one`, więc zużywa generator kolejności tak samo jak `predict_one`.
(`predict_proba_batch` losuje permutacje inaczej niż seria `predict_one`, więc dla losowej
kolejności nie jest jej odpowiednikiem.) Benchmark z niej nie korzysta: bierze głosy
z mierzonego `predict_votes_one`.

### RegressionMethod
Metoda dla lasu regresyjnego (`task = "regression"`): predykcją jest średnia wyjść drzew.
Nie ma `classes`, `l` ani metod głosów i rozkładu. Podklasa podaje tylko
[[#_mean_batch / _mean_one]].

#### RegressionMethod._bind_forest
Odrzuca las inny niż `RandomForestRegressor`; [[#_bind]] z [[trees#fast_reg_trees]].

#### _mean_batch / _mean_one
Haki podklasy, na cechach po [[#_X32]]: `_mean_batch(X) -> (średnie (n,), n_used (n,))`,
`_mean_one(x) -> (średnia, n_used)`. `predict_batch` / `predict_one` to `_X32` i hak.

### FixedVoting
Hard voting **stałej** listy drzew `self.voters` (ta sama dla każdej próbki).
Baza dla [[reference#FullVoting]] i [[margin#RankedVoting]] (MARGIN, MARGINPI, MARGINWC).

#### FixedVoting._fit
`super()._fit(data)`, `voters = trees` (wszystkie drzewa).

#### FixedVoting._votes_batch / _votes_one
Macierz głosów `(n, l)`; każde drzewo z `voters` dodaje 1 w kolumnie swojej klasy
(`votes[rows, tree.predict(X)] += 1`), `n_used = len(voters)` dla wszystkich. Wersja
skalarna: wektor głosów `(l,)`.

### TreeOrder
Kolejność odpytywania drzew przy wczesnym stopie, wspólna dla [[#SequentialPruning]]
i [[regression#SequentialRegression]] (mixin bez własnego `__init__`):
- `fixed` — kolejność lasu,
- `shuffled` — jedna losowa permutacja lasu dla wszystkich próbek, ustalana w `fit`,
- `random` — osobna losowa kolejność dla każdej próbki.

#### _set_order
Wołana w konstruktorze: waliduje `order` ([[params#check_choice]]), zapisuje `order` i `seed`.

#### _init_order
Wołana w `fit` po ustawieniu `trees` i `T`: tworzy `rng = default_rng(seed)`; dla
`shuffled` permutuje **własną kopię** listy drzew (lista ze wspólnego cache nie jest
modyfikowana). `tree_ids[k]` to indeks w `rf.estimators_` `k`-tego drzewa `trees`
(`arange(T)` albo permutacja), żeby kalibracja mogła ułożyć predykcje lasu w kolejności
odpytywania ([[softmax#_trajectories]]). Na końcu zapamiętuje stan generatora w `_rng_start` (dla [[#reset_rng]]).

#### reset_rng
Przywraca stan generatora zaraz po `fit` (`_rng_start`), także przy `seed = None`:
następna predykcja losuje te same permutacje co pierwsza po `fit`.
[[measure#ForestMethods.run]] woła ją przed każdym mierzonym wywołaniem, więc w benchmarku
wyniki `random` nie zależą od `n_repeats` ani od kolejności scenariuszy.

#### _trees_for_one
Drzewa dla jednej próbki w `predict_one`: dla `random` nowa permutacja, inaczej `trees`.

#### _random_orders
`perm[i, k]` = drzewo, które próbka `i` pyta w kroku `k` (`rng.permuted` wierszami, typ
`min_scalar_type(T)` oszczędza pamięć).

### ActiveSet
Próbki jeszcze niezdecydowane w pętli wczesnego stopu wsadowego: **jedna pętla** dla
[[#SequentialPruning._votes_batch]], soft votingu [[glee#Glee._votes_batch / _votes_one|Glee]]
i [[regression#SequentialRegression._mean_batch]], dla każdej kolejności drzew (wcześniej
sześć kopii: osobno `fixed` i `random` w każdej rodzinie). Wzorzec:

```python
out = np.empty(...)                          # wynik dla wszystkich próbek
state = np.zeros(...)                        # wiersz na próbkę aktywną
active = ActiveSet(method, X)                # proba=True: predict_proba
for k in range(method.T):
    pred = active.predict(k)                 # wiersz na próbkę aktywną
    ...                                      # dopisz pred do state
    stop = ...                               # reguła stopu na state
    if stop.any():                           # zwykle nikt: bez kopiowania
        out[active.idx[stop]] = state[stop]
        state, = active.drop(stop, k, state)
        if not active:
            break
out[active.idx] = state                      # próbki, które nie stanęły
return out, active.n_used
```

- `idx` — indeksy (w `X`) próbek aktywnych, rosnąco; `n_used` — `(n,)`, `T` dla tych,
  które nie stanęły; `len(active)` — ile aktywnych.
- `predict(k)` — predykcje kroku `k`, wiersz na próbkę aktywną. Kolejność wspólna
  (`fixed`, `shuffled`): wprost `trees[k]` na cechach próbek aktywnych. `random`:
  permutacje z [[#_random_orders]] (losowane w konstruktorze, w tym samym miejscu strumienia
  `rng` co wcześniej), próbki sortowane po numerze drzewa — każde drzewo dostaje **jedno**
  wywołanie `predict` dla swojej grupy — a wyniki wracają na swoje pozycje.
- `drop(stop, k, *state)` — próbki `stop` dostają `n_used = k + 1` i wypadają z `idx`;
  zwraca tablice `state` bez ich wierszy. Przy kolejności wspólnej kompaktuje też cechy.

Stan pętli (głosy, `S1`/`S2`, średnia i `S`) jest **kompaktowany** przy każdym stopie, a nie
czytany przez `state[idx]` w każdym kroku: odczyt kopiowałby go co krok (dla `S2` soft
votingu `l²` liczb na próbkę). Permutacje `(n, T)` i cechy przy `random` zostają w pełnym
rozmiarze (indeksowane przez `idx`), bo kompaktowanie macierzy `(n, T)` przy każdym stopie
kosztowałoby więcej niż odczyt kolumny. Pomiar na małym configu (51 drzew, zbiory
`sanity`, 4 przebiegi na przemian ze starym kodem): regresja `fixed` bez zmian (0,99–1,02),
klasyfikacja wsadowo szybsza o 9–13%, GLEE soft o 31–44%; wyniki bit w bit te same.

### SequentialPruning
Wczesny stop: drzewa głosują po kolei, aż reguła stopu podklasy (`_stop_batch`) uzna wynik
za pewny. Baza dla [[ib_pruning#IBPruning]], [[hyper#Hyper]], [[glee#Glee]]. Kolejność
drzew: [[#TreeOrder]].

#### SequentialPruning — konstruktor
[[#_set_order]], potem nazwa ([[#InferenceMethod — konstruktor]]).

#### SequentialPruning._fit
`super()._fit(data)`, [[#_init_order]].

#### _stop_batch
Abstrakcyjna: maska `(n,)` próbek, które mogą przestać głosować, dla głosów `(n, l)`.

#### _stop_one
Domyślnie `_stop_batch(votes[None, :])[0]`; podklasy podają szybszą wersję skalarną.

#### SequentialPruning._votes_batch
Hak [[#_votes_batch / _votes_one|_votes_batch]], pętla [[#ActiveSet]] dla każdej kolejności:
w kroku `k` głos dla próbek aktywnych (`votes[arange, active.predict(k)] += 1`), potem
`_stop_batch` na ich głosach; głosy próbek, które stanęły, idą do wyniku. Wynik:
`(votes (n, l), n_used)`.

#### SequentialPruning._votes_one
Głosy `(l,)`, drzewa z [[#_trees_for_one]]. Pętla po drzewach z `_stop_one` po każdym
głosie. Zwraca `(votes, k + 1)`.

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### Kontrakt metody

**Kontrakt `InferenceMethod`:**

```
fit(rf, X_train=None, y_train=None, X_val=None, y_val=None) -> self
predict_batch(X) -> (y_pred, n_used)     X: (n, n_cech)
predict_one(x)   -> (y, n_used)          x: (1, n_cech), jedna próbka
```

- `n_used` to liczba drzew odpytanych dla danej próbki.
- `fit` wiąże metodę z lasem i ustawia `rf`, `trees`, `T`, `n_features` (klasyfikacja także
  `classes`, `l`).
  `X_train` i `y_train` (dane, na których uczono las) oraz `X_val` i `y_val` (zbiór
  walidacyjny, którego las nie widział; `None`, gdy go nie ma) dostaje każda metoda, ale
  używają ich tylko te, które coś z nich szacują: `Hyper` potrzebuje `X_train` (z
  `calib="val"`: `X_val`), metody MARGIN (`MarginEarlyStop`, `MarginPi`, `MarginWorstCase`)
  `X_train` i `y_train` (z `calib="val"`: `X_val` i `y_val`), a `SequentialRegression`
  `X_train` (kalibracja `"oob"`) i `y_train` (`delta_std`).
- `pi` jest atrybutem klasy bazowej o wartości `None`. Metody z poziomem ufności (IB,
  HYPER, GLEE, SOFTMAX) ustawiają go w konstruktorze, a benchmark po tym atrybucie rozpoznaje,
  które metody sprawdzać względem `pi`.
- `task` (`"classification"` w [[#ClassificationMethod]], `"regression"` w
  [[#RegressionMethod]]) mówi, do jakiego lasu metoda pasuje. `fit` metody klasyfikacyjnej na lesie regresyjnym (i odwrotnie) zgłasza
  `ValueError`. `delta` to tolerancja metod regresyjnych, `None` dla pozostałych.
- Drzewa głosują **indeksem klasy** (`0..l-1`), nie etykietą: `RandomForestClassifier`
  koduje `y` wewnętrznie. Zamiana na etykietę to `self.classes[votes.argmax()]` na końcu
  predykcji. Remis rozstrzyga `argmax`, czyli wygrywa klasa o niższym indeksie.

**Klasy zadań** dają publiczne metody predykcji z jednego haka: klasyfikacja
`_votes_batch` / `_votes_one` (głosy i liczba drzew), regresja `_mean_batch` / `_mean_one`.
Nowa metoda nie pisze więc `predict_*` ani `_X32`.

**Dwie klasy pośrednie**, żeby nowa metoda nie pisała własnych pętli:

- `FixedVoting`: hard voting stałej listy drzew `self.voters`, tej samej dla każdej
  próbki. Po `fit` są to wszystkie drzewa (`FullVoting`). Podklasa może w swoim `fit`
  wybrać podzbiór i kolejność (metody MARGIN przez `RankedVoting`).
- `SequentialPruning`: drzewa głosują po kolei, a próbka kończy, gdy reguła stopu uzna
  wynik za pewny. Podklasa podaje tylko `_stop_batch(votes) -> maska (n,)` dla `votes`
  o kształcie `(n, l)`. Opcjonalnie może podać szybszą wersję skalarną `_stop_one(votes)`
  dla `votes` o kształcie `(l,)`; domyślna woła `_stop_batch` na jednym wierszu.

Żeby metodę dało się wybrać w `config.toml`, trzeba ją dopisać do `METHOD_TYPES`
w `src/quick_inference/registry.py` ([[registry#Szczegóły implementacji|registry: Szczegóły implementacji]]).

### Pętle wczesnego stopu (SequentialPruning)

Obie kolejności niżej (i pętle soft votingu GLEE oraz regresji) realizuje jedna pętla
[[#ActiveSet]]; stan pętli jest w niej kompaktowany razem z `active`.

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
[[measure#ForestMethods.run]] przed każdym pomiarem woła [[#reset_rng]], więc każde powtórzenie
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
przyrostek `_shuf` albo `_rand` (`TreeOrder.SUFFIXES`, [[#SUFFIXES]]). Domyślnie jest to `fixed` z `seed = None`; wyjątkiem jest klasyfikacyjny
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
