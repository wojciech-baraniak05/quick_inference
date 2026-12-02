---
tags: [moduł, methods, regresja]
źródło: src/quick_inference/methods/regression.py
aliases: [regression.py]
---

# regression — `src/quick_inference/methods/regression.py`

> Opis metody: [[Metody regresyjne]]

Wczesny stop w regresji: metody odniesienia, mnożniki, wspólna pętla i regresyjne warianty
IB pruning i GLEE. Predykcją lasu jest **średnia** wyjść drzew; próbka kończy, gdy
przedział dla średniej pełnego lasu jest węższy niż tolerancja `delta`:

```
stop po t drzewach, gdy  c[t] * sigma_t <= delta
```

Mnożnik `c[t]` jest liczony dla **skalibrowanego** poziomu `pi_adj >= pi` (patrz
[[calibration#Kalibracja poziomu]]): warunek sprawdzany po każdym drzewie z poziomem `pi` daje w chwili
stopu błąd większy niż `1 - pi`. Ścieżki wyjść drzew w symulacji kalibracji są domyślnie
losowane z wyjść out-of-bag (`calibrate = "oob"`).

## RegressionMethod
Baza metod regresyjnych (`task = "regression"`).

### RegressionMethod.fit
Odrzuca las inny niż `RandomForestRegressor`; ustawia `trees` z
[[base#fast_reg_trees]], `classes = []`, `l = 0`, `T`, `n_features`.

## FullAveraging
Nazwa `full_averaging`: średnia wyjść wszystkich drzew liczona drzewo po drzewie
(regresyjny odpowiednik [[voting#FullVoting]]).

## SklearnRFReg
Nazwa `rf_sklearn`: predykcja lasu ze scikit-learn (`rf.predict`), `n_used = T`. Podklasa
[[#FullAveraging]]: `rf.predict` lasu regresyjnego to ta sama średnia wyjść drzew (suma
w kolejności `rf.estimators_`, potem podział przez `T`), więc wynik jest identyczny. Od
2026-12-02 liczona na `FastRegTree` zamiast przez `rf.predict`, z tego samego powodu co
[[voting#SklearnRF]]: walidacja i joblib scikit-learn dominowały czas w scenariuszu
`online`. `method_type` zostaje `rf_sklearn` ([[registry#method_type]]).

## Funkcje mnożników

### fpc_correction
```python
def fpc_correction(T) -> FloatArray
```
`rho[t] = sqrt((T - t)/(T - 1))` dla `t > 0.05 T`, inaczej `1` — poprawka na populację
skończoną.

### student_multiplier
```python
def student_multiplier(T, pi, t_min=2, nu0=0.0) -> FloatArray
```
`c[t] = q_{df, (1+pi)/2} * sqrt((T - t)/(T t))`, `df = nu0 + t - 1` (kwantyl t-Studenta,
`stdtrit`). `sqrt((T-t)/(T t))` to przedział **predykcyjny** dla średniej wszystkich
`T` drzew, gdy znamy średnią `t` z nich. `inf` tam, gdzie nie wolno przerwać
(`t < t_min` albo `df ≤ 0`). Używana przez [[#IBRegression]] i [[own_regression#OwnRegression]].

### normal_multiplier
```python
def normal_multiplier(T, pi, t_min=2, fpc=True) -> FloatArray
```
`c[t] = z_{(1+pi)/2} * rho[t] / sqrt(t)`; `inf` dla `t < max(t_min, 2)` (odchylenie
wymaga dwóch wyjść). Używana przez [[#GleeRegression]].

### sum_sq_threshold
```python
def sum_sq_threshold(c, delta, nu0=0.0, sigma0_2=0.0) -> FloatArray
```
Przepisuje warunek `c[t] * sigma_t <= delta` na próg dla **sumy kwadratów odchyleń**
`S_t` (którą pętla aktualizuje tanio, algorytmem Welforda):

```
sigma_t^2 = (nu0 * sigma0_2 + S_t) / (nu0 + t - 1)
stop, gdy S_t <= (delta / c[t])^2 * (nu0 + t - 1) - nu0 * sigma0_2
```

Konwencje: `-1` → nie wolno przerwać (`c = inf`), `inf` gdy `c = 0`, `threshold[T] = inf`
(po wszystkich drzewach zawsze koniec). Dzięki temu w pętli nie ma pierwiastków ani
dzielenia.

### worst_case_level
```python
@lru_cache
def worst_case_level(kind, T, pi, t_min, fpc=True) -> float
```
[[calibration#worst_case_on_paths]] na [[calibration#calib_paths]] (tryb `"normal"`, bez
danych) dla mnożnika `kind = "student"` ([[#student_multiplier]], [[#IBRegression]]) albo
`"normal"` ([[#normal_multiplier]], [[#GleeRegression]]). Zostaje w tym module, bo wybiera
mnożnik konkretnej metody. Wynik w cache per `(kind, T, pi, t_min, fpc)`; ok. 2,5 s dla
`T = 501`.

## SequentialRegression
Wspólna pętla wczesnego stopu; podklasa podaje [[#_multiplier]] i [[#_calibrated_pi]].
Atrybuty `nu0 = 0`, `sigma0_2 = 0` (bez a priori).

### SequentialRegression — konstruktor
```python
SequentialRegression(pi=0.99, delta=None, delta_std=None, t_min=None, name=None, order="fixed",
                     seed=None, calibrate="oob", n_calib=CALIB_ROWS)
```
Dokładnie jedno z `delta` (jednostki celu) i `delta_std` (w odchyleniach std `y_train`);
tolerancja > 0, `t_min ≥ 1` ([[base#check_at_least]]), `order` ([[base#_set_order]]),
`calibrate` przez [[calibration#check_calibrate]]. `n_calib` — ile próbek uczących daje
wyjścia out-of-bag dla trybu `"oob"`.

`t_min=None` → `_default_t_min(pi)`, domyślnie atrybut klasy `DEFAULT_T_MIN` (2;
[[#IBRegression]]: 10, [[#GleeRegression]]: [[glee#default_min_votes]]).

Nazwa (`_default_name`): `{PREFIX}_pi{pi}_` + `_name_tail()`, czyli `d{delta}` albo
`ds{delta_std}` + przyrostek kolejności + przyrostek kalibracji (`""`, `_ncal`, `_nocal`).

### _multiplier
Abstrakcyjna: `_multiplier(p)` — tablica `c[t]` dla poziomu `p`, `t = 0..T`.

### _calibrated_pi
Abstrakcyjna: `pi_adj`; wołana w `fit` po ustaleniu `delta`, gdy `calibrate != "none"`.

### _worst_case_pi
```python
def _worst_case_pi(self, kind, fpc=True) -> float
```
`pi_adj` mnożnika bez a priori dla `t_min ≥ 2`: [[#worst_case_level]] w trybie `"normal"`,
[[calibration#worst_case_on_paths]] na [[calibration#oob_paths]]`(standardize=True)` i [[calibration#scale_grid]] w trybie
`"oob"`. Wynik trybu `"oob"` jest liczony raz na las ([[base#forest_memo]], klucz: `kind`,
`pi`, `t_min`, `fpc`, `delta` i [[base#array_key]] `outputs`), więc warianty różniące się
tylko kolejnością drzew (`_rand`, `_shuf`) nie kalibrują się ponownie.

### _oob_paths
```python
def _oob_paths(self, standardize) -> (S, D)
```
[[calibration#oob_paths]] dla `self.outputs`, raz na las ([[base#forest_memo]]): ścieżki
nie zależą od `pi`, `delta` ani metody, więc np. `ib_reg` z różnymi `pi` liczy je raz,
a `own_reg` (`standardize=False`) ma osobny wpis.

### SequentialRegression.fit
1. `super().fit(rf)`; dla `calibrate = "oob"`: `outputs` = [[oob#oob_outputs]] dla
   `n_calib` próbek (brak `X_train` → `ValueError`).
2. `delta` wprost albo `delta_std * std(y_train)` (brak `y_train` albo zerowe odchylenie →
   `ValueError`).
3. [[base#_init_order]] (`rng`, permutacja drzew dla `shuffled`).
4. `pi_adj = _calibrated_pi()` (albo `pi`); `RuntimeWarning`, gdy `pi_adj = 1 > pi`
   (metoda nie przerwie przed `T`: zwiększ `t_min` albo `delta`),
   `multiplier = _multiplier(pi_adj)`,
   `threshold_S = sum_sq_threshold(...)`, kopia jako lista dla szybkiej wersji skalarnej.

### SequentialRegression.predict_batch
Jak [[base#SequentialPruning]], ale zamiast głosów aktualizuje średnią i `S` (Welford):
`d = y - mean; mean += d/(k+1); S += d*(y - mean)`; stop, gdy `S <= threshold_S[k+1]`.
Zatrzymane próbki zapisują `mean` jako predykcję.

### SequentialRegression._predict_batch_random
Kolejność losowa per próbka: [[base#_random_orders]] i [[base#_ask_trees]], jak
w [[base#_votes_batch_random]].

### SequentialRegression.predict_one
Pętla skalarna na floatach Pythona i liście progów (bez narzutu numpy na pojedyncze
liczby).

## IBRegression
`PREFIX = "IBREG"`. Mnożnik: [[#student_multiplier]] z `t_min ≥ 2` — przedział
predykcyjny t-Studenta. `DEFAULT_T_MIN = 10` (konstruktor z `SequentialRegression`):
przy głębokich drzewach 2–4% par drzew daje identyczne wyjście, `S_2 = 0` zatrzymuje próbkę
po 2 drzewach, a kalibracja przy `t_min = 2` daje `pi_adj = 1` (pełny las). Kalibracja: [[#_worst_case_pi]]`("student")` (tryb `"normal"`,
`T = 501`, `pi = 0.98`: `pi_adj ≈ 0.991` dla `t_min = 2`, `≈ 0.984` dla `t_min = 10`).

## GleeRegression
`PREFIX = "GLEEREG"`. Mnożnik: [[#normal_multiplier]]. `t_min=None` →
[[glee#default_min_votes]] (15/30/45), bo przybliżenie normalne jest słabe dla małych `t`.
Kalibracja: [[#_worst_case_pi]]`("normal")` (tryb `"normal"`, `T = 501`, `pi = 0.98`,
`t_min = 15`: `pi_adj ≈ 0.9895`).

## Wynik kalibracji na danych

### Po poprawce `oob_paths` (bootstrap) i `t_min = 10` w `ib_reg` (2026-11-28)
8 zbiorów `generated/regression` (≤ 30 tys. wierszy), seedy 1–2, `T = 501`, `pi = 0,98`,
`delta_std = 0,05`, kalibracja `"oob"`, kolejność `fixed`; odsetek próbek z
`|y - y_full| > delta` (średnio / maks.), przebiegi z naruszeniem > 2% (z 16), średnia
liczba drzew:

| Metoda | przed | po |
|---|---|---|
| `ib_reg` | 1,54% / 4,1%, 6 z 16, 153 (`t_min = 2`) | 1,25% / 3,7%, 1 z 16, 143 |
| `ib_reg`, `random` | 1,42% / 2,8%, 2 z 16, 153 | 1,36% / 1,9%, 0 z 16, 143 |
| `glee_reg` | 1,65% / 4,3%, 4 z 16, 135 | 1,26% / 3,8%, 1 z 16, 144 |
| `own_reg` `nu0 = "auto"` | 2,36% / 5,0%, 8 z 16, 123 (`pi_adj = pi` wszędzie) | 2,02% / 4,8%, 6 z 16, 126 |

Maksima pochodzą z jednego lasu (`reg_large`, seed 1) przy stałej kolejności: wszystkie
próbki pytają te same pierwsze drzewa, więc błędy jednego lasu są skorelowane; przy `random`
ten sam las daje ≤ 1,9%. `own_reg` kalibruje średni błąd po próbkach, więc trafia w `pi`
średnio, a nie w każdym przebiegu.

Głębokie drzewa (`max_depth = None`; `reg_small`, `reg_hard_nonlinear`, `reg_outliers`,
seedy 1–2): `ib_reg` z `t_min = 2` miał `pi_adj ≈ 0,9994` (435 drzew z 501, na części zbiorów
dokładnie 1, czyli pełny las), z `t_min = 10` `pi_adj ≈ 0,984`, 1,98% naruszeń, 197 drzew.
Przy `pi = 0,995` (depth 5) żadna metoda nie dostaje `pi_adj = 1`.

### Przed poprawką
8 zbiorów `generated/regression` (≤ 15 tys. wierszy), `T = 501`, `max_depth = 5`,
`delta_std = 0.05`, seed 1; zgodność z `full_averaging` (średnia / minimum), odsetek
drzew i liczba zbiorów z zgodnością poniżej `pi`. Kalibracja `"oob"` była tu optymistyczna
(dopełnianie ścieżek wyjściami z jej początku, [[calibration#oob_paths]]):

| Metoda (`pi = 0,98`) | bez kalibracji | `"normal"` | `"oob"` |
|---|---|---|---|
| `ib_reg` | 0,970 / 0,956, 27% | 0,989 / 0,978, 32%, 1 z 8 | 0,991 / 0,983, 33%, 0 z 8 |
| `ib_reg`, `random` | 0,964 / 0,941, 27% | 0,980 / 0,967, 32%, 3 z 8 | 0,984 / 0,977, 32%, 1 z 8 |
| `glee_reg` | 0,975 / 0,956, 27% | 0,986 / 0,975, 31%, 2 z 8 | 0,983 / 0,967, 29%, 1 z 8 |
| `own_reg` `nu0 = 5`, `t_min = 1` | 0,978 / 0,960, 28% | 0,979 / 0,962, 28% | — |
| `own_reg` `nu0 = "auto"`, `t_min = 2` | — | 0,977 / 0,960, 28% | 0,978 / 0,959, 28%, 4 z 8 |
| `own_reg` `nu0 = "auto"`, `random` | — | — | 0,980 / 0,974, 28%, 3 z 8 |

Przy `pi = 0,995`: `ib_reg` `"normal"` 0,9966 (2 z 8 poniżej `pi`, 38% drzew), `"oob"`
0,9981 (0 z 8, 40%); `glee_reg` 0,9961 / 0,9950 (37% / 36%); `own_reg` `"auto"`
0,9949 (35%).

Wnioski:
- Kalibracja usuwa główny błąd: wielokrotne sprawdzanie warunku.
- `"oob"` zamiast `"normal"` zmienia niewiele: `ib_reg` trzyma `pi` na wszystkich zbiorach
  kosztem ok. 1–2 p.p. drzew, `glee_reg` przesuwa się wzdłuż tej samej krzywej (mniej
  drzew, niższa zgodność). Odejście wyjść od normalności nie jest więc głównym źródłem
  różnicy.
- `own_reg` z kalibracją średnią trafia w `pi` **w oczekiwaniu** (`random`: 0,980), ale
  przy `order = "fixed"` wszystkie próbki dzielą jedną kolejność drzew i wynik jednego lasu
  waha się o ±1–2 p.p. (`reg_outliers`: 0,959 przy `fixed`, 0,980 przy `random`). To
  rozrzut, nie obciążenie; do porównań lepiej używać `random` albo wielu seedów.
- `nu0 = "auto"` (od 2,4 do 34 na tych zbiorach) daje praktycznie to samo co `nu0 = 5`:
  zgodność 0,978 wobec 0,980, tyle samo drzew.

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

Warianty regresyjne z dokumentu projektu (algorytmy 2 i 5). Las to
`RandomForestRegressor`, predykcją pełnego zespołu jest średnia wyjść drzew `y_T`,
a predykcja po `t` drzewach `y_t` jest zgodna z pełną, gdy `|y_t - y_T| <= delta`.

### Klasy

- `RegressionMethod`: baza. `fit` wymaga lasu regresyjnego i ustawia `trees` na listę
  `FastRegTree`. Kontrakt predykcji jest ten sam co w [[base#Typy i kontrakt metody|base: Typy i kontrakt metody]], tylko `y_pred` to liczby.
- `SklearnRFReg` (`rf_sklearn`): to samo co `rf.predict` (podklasa `FullAveraging`,
  liczona na `FastRegTree`).
- `FullAveraging` (`full_averaging`): średnia wszystkich drzew, liczona drzewo po drzewie.
  Odpowiednik `full_voting`: różnica czasu względem metod z wczesnym stopem pokazuje zysk
  z przerywania, a nie różnice implementacji.
- `SequentialRegression`: wspólne pętle wczesnego stopu. Podklasa podaje tylko tablicę
  mnożników `_multiplier()`.
- `IBRegression` (`ib_reg`), `GleeRegression` (`glee_reg`) tutaj, `OwnRegression`
  (`own_reg`) w `own_regression.py` ([[own_regression#OwnRegression — IB z a priori wariancji wyjść|own_regression: OwnRegression — IB z a priori wariancji wyjść]]). Kalibracja poziomu ([[calibration#Kalibracja poziomu pi_adj|calibration: Kalibracja poziomu pi_adj]])
  jest w `calibration.py`.

### Warunek stopu jako próg sumy kwadratów

Wszystkie trzy metody mają warunek postaci

```
c[t] * sigma_t <= delta
sigma_t^2 = (nu0 * sigma0_2 + S_t) / (nu0 + t - 1)
```

gdzie `S_t` to suma kwadratów odchyleń `t` dotychczasowych wyjść od ich średniej. Dla
`nu0 = 0` (IB, GLEE) `sigma_t` to zwykłe odchylenie standardowe `s_t` z `t - 1`
w mianowniku; `nu0 > 0` to a priori metody własnej. Warunek da się przekształcić tak, żeby
po lewej zostało samo `S_t`:

```
S_t <= threshold_S[t] = (delta / c[t])^2 * (nu0 + t - 1) - nu0 * sigma0_2
```

`sum_sq_threshold` liczy tę tablicę raz w `fit()`. W pętli zostaje aktualizacja
średniej i `S_t` (algorytm Welforda, jak w algorytmie 2 dokumentu) oraz jedno porównanie,
bez pierwiastka i dzielenia. Konwencje tablicy:

- `threshold_S[t] = -1`: po `t` drzewach nie wolno przerwać (`t < t_min` albo mnożnik
  nieskończony). `S_t >= 0`, więc warunek nigdy nie zachodzi. Ważne przy identycznych
  wyjściach pierwszych drzew: `S_t = 0` nie może zatrzymać próbki przed `t_min`,
- `threshold_S[T] = inf`: po wszystkich drzewach zawsze koniec, więc każda próbka dostaje
  predykcję i `n_used <= T`,
- ujemny próg przy `nu0 > 0` oznacza, że samo a priori wyklucza stop po tylu drzewach.

Pętle `predict_batch` (kolejność `fixed` i `shuffled`), `_predict_batch_random`
i `predict_one` mają tę samą budowę co w `SequentialPruning` ([[base#Pętle wczesnego stopu (SequentialPruning)|base: Pętle wczesnego stopu (SequentialPruning)]]), ze stanem
`(srednia, S)` zamiast macierzy głosów. Kolejność drzew obie klasy biorą ze wspólnego
mixinu `TreeOrder` (`base.py`).

### Mnożniki

- `student_multiplier(T, pi, t_min, nu0)`: `c[t] = q * sqrt((T - t) / (T * t))`, gdzie `q`
  to kwantyl rzędu `(1 + pi) / 2` rozkładu t-Studenta o `nu0 + t - 1` stopniach swobody
  (`scipy.special.stdtrit`). Dla `nu0 = 0` to wzór (2) dokumentu: przedział predykcyjny
  dla średniej pozostałych `T - t` wyjść, przeliczony na różnicę `y_T - y_t`. Wymaga
  `t >= 2`.
- `normal_multiplier(T, pi, t_min, fpc)`: `c[t] = z * rho[t] / sqrt(t)` z kwantylem
  rozkładu normalnego i poprawką na populację skończoną `rho[t]` (`fpc_correction`, ta sama
  co w klasyfikacyjnym GLEE). To wzór (6) dokumentu.

Oba mnożniki zależą tylko od `T`, `pi` i parametrów metody, nie od `delta` ani od danych.
W `fit()` są liczone dla skalibrowanego poziomu `pi_adj` zamiast `pi` ([[calibration#Kalibracja poziomu pi_adj|calibration: Kalibracja poziomu pi_adj]]).

### Parametry

- `delta` albo `delta_std` (dokładnie jedno). `delta` to tolerancja w jednostkach zmiennej
  celu, tak jak w dokumencie. `delta_std` podaje ją w odchyleniach standardowych `y_train`
  i jest przeliczane na `delta` w `fit()`; istnieje po to, żeby jeden blok configu miał
  sens na zbiorach o różnej skali celu. Po `fit` zawsze obowiązuje `self.delta`.
- `t_min`: najmniejsza liczba drzew przed stopem. `IBRegression`: domyślnie 10. Przy
  głębokich drzewach (`max_depth = None`) 2–4% par drzew daje identyczne wyjście (liść z tą
  samą próbką uczącą), więc przy `t_min = 2` część próbek ma `S_2 = 0` i staje po dwóch
  drzewach: bez kalibracji ok. 4% próbek, z czego 75–80% z błędem większym niż `delta`.
  Kalibracja tego nie naprawi (żaden mnożnik nie odrzuca `S_t = 0`), więc dawała
  `pi_adj = 1`, czyli pełny las. `fit` ostrzega teraz (`RuntimeWarning`), gdy
  `pi_adj = 1 > pi`. `t_min = 10` (najmniej, co wymaga `s_t`: 2) to wartość z kodu, nie
  z dokumentu. `GleeRegression`: domyślnie `None`, czyli wartość z klasyfikacyjnego
  GLEE (`default_min_votes`: 15, 30 albo 45). Powód: kwantyl normalny nie rośnie przy małym `t`
  tak jak kwantyl t-Studenta, więc z `t_min = 2` metoda staje po 2–3 drzewach, gdy ich
  wyjścia są przypadkiem bliskie (w próbnym przebiegu `agree_full` 0,80–0,94 przy
  `pi = 0,98`). Dokument wymaga tylko `t_min >= 2`; wartość domyślna jest decyzją kodu.
- `fpc` (`GleeRegression`): poprawka na populację skończoną.
- `order`, `seed`: jak w klasyfikacji ([[Opcje wspólne#order]]).
- Domyślne nazwy: `IBREG_pi98_d5` (z `delta = 5`), `GLEEREG_pi98_ds0.05` (z `delta_std`).
- `pi = 1` daje nieskończony kwantyl, czyli metodę, która nigdy nie przerywa.

Założenie obu wariantów: wyjścia drzew dla ustalonej próbki są w przybliżeniu niezależne
i normalne. `pi` nie jest gwarancją dla danych, więc `agree_full` trzeba mierzyć.
