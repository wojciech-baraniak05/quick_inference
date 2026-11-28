---
tags: [moduł, methods, regresja]
źródło: src/methods/regression.py
aliases: [regression.py]
---

# regression — `src/methods/regression.py`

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

## SklearnRFReg
Nazwa `rf_sklearn`: `rf.predict` lasu regresyjnego, `n_used = T`.

## FullAveraging
Nazwa `full_averaging`: średnia wyjść wszystkich drzew liczona drzewo po drzewie
(regresyjny odpowiednik [[voting#FullVoting]]).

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
SequentialRegression(pi=0.99, delta=None, delta_std=None, t_min=2, name=None, order="fixed",
                     seed=None, calibrate="oob", n_calib=CALIB_ROWS)
```
Dokładnie jedno z `delta` (jednostki celu) i `delta_std` (w odchyleniach std `y_train`);
tolerancja > 0, `t_min ≥ 1` ([[base#check_at_least]]), `order` ([[base#_set_order]]),
`calibrate` przez [[calibration#check_calibrate]]. `n_calib` — ile próbek uczących daje
wyjścia out-of-bag dla trybu `"oob"`.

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
`"oob"`.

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
predykcyjny t-Studenta. Domyślne `t_min = 10` (konstruktor jak w `SequentialRegression`):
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
