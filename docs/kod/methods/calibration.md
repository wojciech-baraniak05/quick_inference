---
tags: [moduł, methods, regresja]
źródło: src/methods/calibration.py
aliases: [calibration.py]
---

# calibration — `src/methods/calibration.py`

Kalibracja poziomu `pi_adj` regresyjnych metod wczesnego stopu ([[regression]],
[[own_regression]]): symulacja ścieżek wyjść drzew i błędu w chwili stopu. Moduł nie zna
klas metod — dostaje mnożnik jako funkcję `Multiplier` (`p -> c[t]`).

## Kalibracja poziomu

Dlaczego: przedział z poziomem `pi` jest poprawny dla **ustalonego** `t`, ale próbka staje
przy **pierwszym** `t`, w którym `sigma_t` jest przypadkiem małe. Nawet przy idealnie
normalnych wyjściach drzew `ib_reg` (`T = 501`, `pi = 0.98`, `t_min = 2`) myli się w chwili
stopu w 4,1% przypadków zamiast 2%. Kalibracja dobiera `pi_adj` tak, żeby w symulacji
`P(|y_stop - y_T| > delta) <= 1 - pi`.

Tryby (`calibrate`, typ `CalibMode`, przyrostek nazwy `CALIBRATE_SUFFIX`):

| Tryb | Ścieżki wyjść drzew | Przyrostek |
|---|---|---|
| `"oob"` (domyślnie, `True`) | bootstrap z wyjść out-of-bag jednej próbki uczącej na ścieżkę ([[#oob_paths]]) | — |
| `"normal"` | `N(0, 1)`, bez danych ([[#calib_paths]]) | `_ncal` |
| `"none"` (`False`) | bez kalibracji, `pi_adj = pi` | `_nocal` |

Dlaczego `"oob"`: wyjścia drzew nie są normalne (skośność 0,4–1,4, na `reg_collinear`
kurtoza ~16). Dla próbki testowej każde drzewo jest out-of-bag, więc wyjścia out-of-bag
próbki uczącej to próbka z tego samego rozkładu co wyjścia drzew w punkcie testowym.
Sprawdzone: błąd przewidziany na ścieżkach OOB zgadza się z błędem na ścieżkach z wyjść
testowych (np. `reg_outliers`, `own_reg`: 1,8% wobec 2,1%).

| Stała | Rola |
|---|---|
| `CALIB_CELLS = 5e6`, `CALIB_MAX_PATHS = 10000` | liczba ścieżek `min(10000, 5e6 / T)` (co najmniej 1000) |
| `CALIB_SEED = 0` | symulacja powtarzalna |
| `CALIB_GRID` | 121 wartości `delta / sigma` z `[1e-3, 1e2]` (najgorszy przypadek) |
| `CALIB_STEPS = 20`, `CALIB_P_MAX` | bisekcja w skali `log(1 - p)` na `[pi, 1 - 1e-12]` |
| `CALIB_ROWS = 5000` | domyślne `n_calib`: próbki uczące, z których wyjść losowane są ścieżki |
| `CALIB_MIN_OOB = 10` | najmniej drzew out-of-bag próbki użytej w kalibracji |

### n_paths
Liczba ścieżek dla lasu `T` drzew: `min(10000, 5e6 / T)`, co najmniej 1000.

### path_stats
```python
def path_stats(Z) -> (S, D)
```
Ścieżki wyjść `Z` (`n × T`) → `S[:, t-1]` suma kwadratów odchyleń pierwszych `t` wyjść,
`D[:, t-1] = |średnia_t - średnia_T|` (`float32`).

### calib_paths
```python
def calib_paths(T, seed=CALIB_SEED) -> (S, D)
```
[[#path_stats]] dla [[#n_paths]] ścieżek `T` wyjść `N(0, 1)`.

### oob_paths
```python
def oob_paths(outputs, T, standardize, seed=CALIB_SEED) -> (S, D)
```
[[#path_stats]] dla ścieżek `T` wyjść losowanych z wyjść out-of-bag (`outputs`
z [[oob#oob_outputs]], `NaN` dla drzew, które widziały próbkę). Każda ścieżka to jedna
losowa próbka ucząca z `m >= CALIB_MIN_OOB` wyjściami (ok. 37% z `T`) i `T` wyjść
losowanych **ze zwracaniem** z jej `m` wyjść (bootstrap). Średnia `T` wyjść gra rolę
predykcji pełnego lasu.

Dlaczego bootstrap całej ścieżki: początek ścieżki i jej reszta mają być niezależne przy
danym rozkładzie, tak jak drzewa odpytane i nieodpytane dla próbki testowej. Poprzednia
wersja brała najpierw `m` wyjść bez powtórzeń, a resztę ze zwracaniem z tych samych `m`,
więc średnia `T` wyjść była ściągana do średniej początku ścieżki: `D_t` o ok. 20% za
małe przy `t ≈ 0,65 m`, błąd w chwili stopu 2–3 razy za mały, kalibracja optymistyczna
(test: `test_oob_paths_do_not_shrink_distance_to_full_mean`).

Powtórzenia: dwa wyjścia pokrywają się z prawdopodobieństwem ok. `1/m`, a w głębokich
drzewach także naprawdę (liść z tą samą próbką uczącą). Rozrzut jest wtedy zerowy, więc
przy `t_min = 2` próbka staje po dwóch drzewach niezależnie od `p` i kalibracja daje
`pi_adj = 1` (pełny las, ostrzeżenie w [[regression#SequentialRegression]]). Dlatego
[[regression#IBRegression]] ma domyślnie `t_min = 10`.
- `standardize=True` ([[regression#IBRegression]], [[regression#GleeRegression]]): wyjścia każdej próbki
  sprowadzone do średniej 0 i odchylenia 1, próbki o stałych wyjściach pominięte — zostaje
  sam kształt rozkładu,
- `False` ([[own_regression#OwnRegression]]): w jednostkach celu.

Brak próbek spełniających warunki → `ValueError`. Wyjścia sortowane w wierszu (NaN na
końcu), więc losowanie to indeks `floor(U * liczba_wyjść)`.

### stop_error_rate
```python
def stop_error_rate(R, D, deltas) -> FloatArray
```
Dla każdego `delta`: odsetek ścieżek z błędem `> delta` w chwili stopu, gdzie
`R[:, t-1] = c[t] * sigma_t` (stop, gdy `R <= delta`; po `T` zawsze). Bez pętli po `delta`:
bieżące minimum `M_t` mówi, że ścieżka staje po `t` drzewach dla `delta ∈ [M_t, M_{t-1})`,
a myli się dla `delta ∈ [M_t, min(M_{t-1}, D_t))`; przedziały są rozłączne, więc liczba
błędnych ścieżek to dwa `searchsorted` po posortowanych końcach.

### calibrated_level
```python
def calibrated_level(pi, error_at) -> float
```
Najmniejsze (z dokładnością bisekcji) `p >= pi` z `error_at(p) <= 1 - pi`. Gdy wystarcza
`pi` → `pi`; gdy nie wystarcza nawet `p ≈ 1` → `1.0` (metoda nie przerywa).

### scale_grid
```python
def scale_grid(outputs, delta) -> FloatArray
```
Siatka `delta / sigma` dla trybu `"oob"`: wartości `CALIB_GRID` między kwantylami rzędu
`CALIB_SCALE_Q = 0,005` i `0,995` stosunku `delta / odchylenie wyjść OOB` próbek, razem
z tymi kwantylami. Najgorszy przypadek liczony jest tylko po skalach, które występują
w danych.

### spread
```python
def spread(S, dof) -> FloatArray
```
`sigma_t = sqrt(S / dof)` dla sum kwadratów `S (n, T)` i stopni swobody `dof (T,)`;
`inf`, gdy `dof <= 0`.

### half_widths
```python
def half_widths(c, s) -> FloatArray
```
`R[:, t-1] = c[t] * s_t` — połowa szerokości przedziału po `t` drzewach (stop, gdy
`R <= delta`); `inf` tam, gdzie po `t` drzewach nie wolno przerwać. Wejście dla
[[#stop_error_rate]].

### worst_case_on_paths
```python
def worst_case_on_paths(pi, multiplier, S, D, grid=CALIB_GRID) -> float
```
`pi_adj` dla mnożnika bez a priori na ścieżkach o odchyleniu 1. Reguła bez a priori zależy
tylko od `delta / sigma`, więc błąd jest liczony dla każdego `delta / sigma` z `grid`
i brany **najgorszy**: gwarancja dla próbki o dowolnej skali wyjść z `grid`, uśredniona po
kształtach ścieżek (przy ścieżkach normalnych — dla każdej próbki).

### check_calibrate
`calibrate` jako `CalibMode`: `True` → `"oob"`, `False` → `"none"`; inna wartość →
`ValueError`.
