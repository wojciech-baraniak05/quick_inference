---
tags: [moduł, methods, kalibracja]
źródło: src/quick_inference/calib_data.py
aliases: [calib_data.py, oob, validation, out-of-bag]
---

# calib_data — `src/quick_inference/calib_data.py`

> Opis: [[Opcje wspólne#calib]]

Dane kalibracji: predykcje lasu na próbkach, których drzewo nie widziało przy uczeniu.
Dwa źródła, wybierane opcją `calib`:

- **out-of-bag** (`calib = "oob"`, domyślnie): na danych uczących lasu głosują tylko
  drzewa, które danej próbki nie widziały (nie było jej w ich bootstrapie),
- **zbiór walidacyjny** (`calib = "val"`): las go nie widział, więc na każdą próbkę
  głosują **wszystkie** `T` drzew.

[[hyper#Hyper]] i [[own#Own]] biorą głosy przez [[#calibration_votes]], metody MARGIN
([[margin#RankedVoting]]) zbiór z etykietami przez [[#calibration_set]] — jedno miejsce
wyboru źródła i jeden komunikat o brakujących danych ([[base#FitData]]). Metody regresyjne
([[regression#SequentialRegression]], [[own_regression#OwnRegression]]) biorą wyjścia
out-of-bag ([[#oob_outputs]], [[#oob_variance_stats]]), a SOFTMAX z soft votingiem liście
drzew z ich rozkładami klas ([[#calibration_leaf_ids]]). Do 2026-12-06 były to dwa moduły,
`oob.py` i `validation.py`, a zbiór kalibracyjny MARGIN był w `margin.py`.

## Wybór źródła

### calibration_votes
```python
def calibration_votes(rf, calib, data: FitData, n_max, owner) -> IntArray
```
`votes[n, c]` dla co najwyżej `n_max` próbek: [[#val_votes]] z `data.val(...)` przy
`calib = "val"`, inaczej [[#oob_votes]] z `data.train(...)`. `owner` (nazwa metody) idzie
do komunikatu o brakujących danych.

### calibration_set
```python
def calibration_set(rf, calib, data: FitData, n_max, owner) -> (pred, y)
```
[[#val_calibration_set]] z `data.labelled_val(...)` albo [[#oob_calibration_set]]
z `data.labelled_train(...)`.

### calibration_leaf_ids
```python
def calibration_leaf_ids(rf, calib, data: FitData, n_max, owner) -> (ids, table)
```
Dla soft votingu ([[softmax#_trajectories]]): [[#val_leaf_ids]] z `data.val(...)` albo
[[#oob_leaf_ids]] z `data.train(...)`.

### _leaf_ids
```python
def _leaf_ids(parts, n, l) -> (ids, table)
```
`parts`: dla każdego drzewa trójka (drzewo, pozycje próbek, ich cechy). `ids[i, p]` to wiersz
`table` z rozkładem klas (`FastTree.leaf_proba`) liścia drzewa `i` dla próbki `p` (`int32`,
`-1`: drzewo jej nie ocenia). Tabela `(R, l)` ma tylko liście, do których doszła któraś
próbka (`np.unique` na drzewo), więc las bez limitu głębokości nie daje tabeli wszystkich
węzłów. Przy 501 drzewach i 20 000 próbkach `ids` zajmuje ok. 40 MB, a tabela trójwymiarowa
`(T, n, l)` w `float64` zajęłaby ok. 240 MB.

### nonempty_votes
`nonempty_votes(votes) -> IntArray`: wiersze `(n, l)` z choć jednym głosem (próbka bez drzew
OOB odpada); żaden → `ValueError`. Używają [[hyper]] (a priori) i [[softmax]] (urny).

### votes_from_predictions
```python
def votes_from_predictions(pred, l) -> IntArray
```
`votes[n, c]` = liczba drzew głosujących na `c` (wartości `-1` pomijane).


### _random_rows
`_random_rows(n, n_max, seed)`: indeksy (rosnąco) co najwyżej `n_max` losowych spośród `n`
wierszy (bez zwracania); `None` albo `n_max >= n` → wszystkie. Wspólne dla
[[#sample_rows]] i [[#val_rows]].

## Out-of-bag

### sample_rows
```python
def sample_rows(rf, X_train, n_max=None, seed=0) -> IntArray
```
Wybiera wiersze `X_train` do kalibracji:
1. Las musi mieć `bootstrap=True` (inaczej nie ma OOB) → inaczej `ValueError`.
2. Liczba wierszy `X_train` musi się zgadzać z `rf._n_samples` (to muszą być **te same**
   dane, na których uczono las).
3. `n_max is None` albo `>= n` → wszystkie wiersze; inaczej `n_max` losowych (bez
   zwracania, `seed`), posortowanych rosnąco.

### oob_predictions
```python
def oob_predictions(rf, X_train, rows) -> list[(oob, pred)]
```
Lista par, po jednej na drzewo (kolejność `rf.estimators_`):
- `oob` — pozycje w `rows`, których drzewo nie widziało,
- `pred` — predykcje drzewa dla tych próbek (indeksy klas albo wartości w regresji).

Liczona **raz na las** ([[memo#forest_memo]]) z kluczem: liczba wierszy `X_train`
i odcisk ([[memo#array_key]]) `rows` oraz cech `X_train[rows]`. Wszystkie metody
kalibrowane out-of-bag na tych samych wierszach (HYPER, OWN, MARGIN*, metody regresyjne)
dostają tę samą listę (tablice tylko do odczytu), a [[#oob_votes]], [[#oob_outputs]],
[[#oob_variance_stats]] i [[calib_data#oob_calibration_set]] iterują po niej jak wcześniej
po generatorze, więc wyniki są identyczne. Różne `n_max` (np. `n_prior = 20000`
i `n_calib = 5000`) to różne wiersze, więc osobne wpisy. Pamięć: przy 20 000 wierszy
i 501 drzewach ok. 60 MB na las, zwalniane razem z lasem.

Jak (w `_oob_positions`, wspólnym z [[#oob_leaf_ids]]; `_oob_predictions` dokłada predykcje):
- indeksy bootstrapu: dla `BaggingClassifier` `rf.estimators_samples_` (jego
  `_get_estimators_indices()` daje pary (cechy, próbki), nie same próbki), dla lasu
  `rf._get_estimators_indices()` (generator sklearn, nie trzyma wszystkich naraz) albo
  `rf.estimators_samples_` w starszych wersjach,
- `np.bincount(in_bag, minlength=n)[rows] == 0` → próbki spoza bootstrapu,
- drzewa z [[trees#fast_trees]] albo [[trees#fast_reg_trees]] zależnie od typu lasu.

### oob_votes
```python
def oob_votes(rf, X_train, n_prior=None, seed=0) -> IntArray
```
Macierz `votes[n, i]` = ile drzew OOB dla próbki `n` głosuje na klasę `i`. Suma w wierszu
to liczba drzew OOB dla próbki (ok. `0.37 T`), **nie** `T`. Używa [[#sample_rows]]
i [[#oob_predictions]]. Wejście dla [[hyper#prior_from_votes]] / [[hyper#topk_prior]] / [[hyper#subset_priors]].

### oob_leaf_ids
```python
def oob_leaf_ids(rf, X_train, n_max=None, seed=0) -> (ids, table)
```
[[#_leaf_ids]] dla próbek uczących: `ids[i, n] = -1`, gdy drzewo `i` widziało próbkę `n`.
Raz na las i wiersze ([[memo#forest_memo]], klucz jak w [[#oob_predictions]]). Wejście urn
[[softmax#urn_leaf_trajectories]].

### oob_variance_stats
```python
def oob_variance_stats(rf, X_train, n_max=None, seed=0) -> (variances, dof)
```
Jak wyżej, plus stopnie swobody `m - 1` (`m` — liczba drzew OOB próbki). Wejście mediany
`sigmaoob_2` w [[own_regression#OwnRegression]] (stopni swobody nie używa).

### oob_outputs
```python
def oob_outputs(rf: RandomForestRegressor, X_train, n_max=None, seed=0) -> FloatArray
```
Macierz `out[n, i]` (`float32`, `n × T`) = wyjście drzewa `i` dla próbki uczącej `n`, gdy
drzewo jej nie widziało, inaczej `NaN`. Dla próbki testowej każde drzewo jest out-of-bag,
więc wiersz to próbka z rozkładu wyjść drzew w danym punkcie. Wejście kalibracji
`calibrate = "oob"` ([[calibration#oob_paths]], [[calibration#scale_grid]]).

### oob_calibration_set
```python
def oob_calibration_set(rf, X_train, y_train, n_calib=None, seed=0) -> (pred, y)
```
Zbiór kalibracyjny z OOB:
- `pred[i, n]` — indeks klasy drzewa `i` dla próbki `n`, **`-1`** gdy drzewo widziało
  próbkę,
- `y[n]` — indeks klasy prawdziwej.

Używa [[#sample_rows]] i [[#oob_predictions]]. Zostawia tylko próbki z ≥ 2
głosującymi drzewami (margines bez jednego drzewa musi być określony). Odpowiednik dla
`calib="val"`: [[#val_calibration_set]].


## Zbiór walidacyjny

### val_rows
```python
def val_rows(X_val, n_max=None, seed=0) -> IntArray
```
Indeksy (rosnąco) co najwyżej `n_max` losowych wierszy; `None` = wszystkie. Pusty zbiór →
`ValueError`. Odpowiednik [[calib_data#sample_rows]] bez sprawdzania bootstrapu.

### _features
```python
def _features(rf, X_val, rows) -> Features
```
Wybrane wiersze jako `float32` + sprawdzenie liczby cech (w przeciwieństwie do `X_train`
w OOB, `X_val` nie musi pochodzić z danych lasu, więc trzeba to sprawdzić).

### _tree_predictions
```python
def _tree_predictions(rf, X) -> ndarray (T, n), int16
```
`pred[i, n]` = indeks klasy drzewa `i` dla próbki `n`. Liczone **raz na las i cechy**
([[memo#forest_memo]], klucz: [[memo#array_key]] cech), więc HYPER_val, MARGIN*_val i OWN
z `calib = "val"` jednego lasu przechodzą drzewami przez zbiór walidacyjny raz (tablica
tylko do odczytu).

### val_predictions
```python
def val_predictions(rf, X_val, n_max=None, seed=0) -> NDArray[int16]
```
`pred[i, n]` = indeks klasy drzewa `i` (kolejność `rf.estimators_`) dla co najwyżej `n_max`
losowych próbek walidacyjnych, z [[#_tree_predictions]] (tylko do odczytu, wspólne
z [[#val_votes]]). Bez etykiet: [[softmax#_trajectories]] (`calib = "val"`) bierze z niego
trajektorie głosów w kolejności odpytywania.

### val_leaf_ids
```python
def val_leaf_ids(rf, X_val, n_max=None, seed=0) -> (ids, table)
```
[[#_leaf_ids]] dla próbek walidacyjnych (wszystkie drzewa, bez `-1`), raz na las i cechy.
Odpowiednik [[#oob_leaf_ids]].

### val_votes
```python
def val_votes(rf, X_val, n_max=None, seed=0) -> IntArray
```
`votes[n, i]` = ile drzew głosuje na klasę `i` dla próbki walidacyjnej `n`; suma w wierszu
= `T`. Liczone z [[#val_predictions]]. Odpowiednik [[#oob_votes]].

### val_calibration_set
```python
def val_calibration_set(rf, X_val, y_val, n_max=None, seed=0) -> (pred, y)
```
- `pred[i, n]` — indeks klasy drzewa `i` dla próbki `n` (`int16`),
- `y[n]` — indeks klasy prawdziwej w `rf.classes_` (`searchsorted`).

Sprawdza zgodność długości `X_val` i `y_val`. Predykcje z [[#_tree_predictions]] dla
wszystkich wylosowanych wierszy (wspólne z [[#val_votes]]); próbki klas, których las nie
zna (nie było ich w danych uczących), są potem pomijane. Odpowiednik [[#oob_calibration_set]]
(tam `-1` oznacza drzewo, które widziało próbkę; tu takich nie ma).

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

Każdą próbkę uczącą oceniają tylko drzewa, które jej nie widziały przy uczeniu. Daje to
nieobciążone głosy lasu bez osobnego zbioru walidacyjnego. Korzystają z tego `Hyper`
(głosy) i metody MARGIN (predykcje każdego drzewa osobno). Wszystkie one (i `Own`) mają
parametr `calib`: `"oob"` (domyślnie) albo `"val"`, czyli zbiór walidacyjny (koniec
rozdziału).

- `sample_rows(rf, X_train, n_max, seed)` losuje co najwyżej `n_max` wierszy i przy
  okazji sprawdza dwie rzeczy: że las był uczony z `bootstrap=True` oraz że `X_train` ma
  tyle wierszy, na ilu uczono las. Druga kontrola łapie pomyłkowe podanie innego zbioru.
  `seed` jest domyślnie 0 w obu metodach, więc przy tym samym `n` `Hyper`
  i metody MARGIN dostają te same wiersze.
- `oob_predictions(rf, X_train, rows)` jest generatorem po drzewach. Dla każdego drzewa
  zwraca `oob` (pozycje **w `rows`**, nie w `X_train`, których drzewo nie widziało)
  i przewidziane dla nich indeksy klas.
- `oob_votes` sumuje te predykcje do macierzy głosów `(n, l)`.
- Dla lasu regresyjnego `oob_predictions` zwraca wyjścia drzew zamiast indeksów klas,
  a `oob_variance_stats` liczy z nich dla każdej próbki uczącej wariancję (z `n - 1`
  w mianowniku) wyjść drzew, które jej nie widziały. Próbki z mniej niż dwoma takimi
  drzewami są pomijane. Średnia i suma kwadratów są aktualizowane drzewo po drzewie, więc
  macierz `T × n` nie powstaje. Korzysta z tego `OwnRegression` ([[own_regression#OwnRegression — GLEE z wartością startową rozrzutu z OOB|own_regression: OwnRegression — GLEE z wartością startową rozrzutu z OOB]]).

Scikit-learn nie przechowuje indeksów bootstrapu, tylko odtwarza je z ziarna każdego
drzewa. Kod używa prywatnego `rf._get_estimators_indices()` (generator, nie trzyma
wszystkich indeksów naraz), a gdy go nie ma, publicznego `rf.estimators_samples_`.
`BaggingClassifier` ma metodę o tej samej nazwie, ale zwraca pary (indeksy cech, indeksy
próbek), więc dla baggingu kod bierze od razu `rf.estimators_samples_` (indeksy próbek
z powtórzeniami; `bootstrap` i `_n_samples` bagging też ma).
Liczba wierszy uczących jest czytana z prywatnego `rf._n_samples`. To miejsca, które mogą
wymagać poprawki po zmianie wersji scikit-learn.

**Zbiór walidacyjny (`calib="val"`).** Funkcje `val_*` dają te same dane z próbek, których
las w ogóle nie widział (`X_val`, `y_val` z `fit`). Głosuje na nie każde drzewo, więc
każda próbka ma `T` głosów zamiast ok. 37% lasu, a las nie musi mieć `bootstrap=True`.
Kosztem jest mniej danych do uczenia lasu ([[measure#ForestMethods — metody jednego lasu|measure: ForestMethods — metody jednego lasu]]).

- `val_rows(X_val, n_max, seed)` losuje co najwyżej `n_max` wierszy, jak `sample_rows`.
- `val_votes(rf, X_val, n_max, seed)`: macierz głosów `(n, l)` o sumie `T` w wierszu,
  zamiennik `oob_votes` w `Hyper`.
- `val_calibration_set(rf, X_val, y_val, n_max, seed)`: `(pred, y)` w formacie
  [[#oob_calibration_set]] ([[margin#Zbiór kalibracyjny — calibration_set|margin: Zbiór kalibracyjny]]), bez `-1`. Próbki klas, których nie ma
  w `rf.classes_` (klasa nie trafiła do danych uczących), są pomijane.
- Obie funkcje sprawdzają liczbę cech `X_val`, bo `FastTree` nie waliduje wejścia.

`fit` metody z `calib="val"` bez zbioru walidacyjnego zgłasza `ValueError`, a benchmark
pomija ją z komunikatem. `own_reg` nie ma tej opcji: `sigmaoob_2` liczy zawsze out-of-bag.
