---
tags: [moduł, methods, metoda, własne, regresja]
źródło: src/quick_inference/own_regression.py
aliases: [own_regression.py]
---

# own_regression — `src/quick_inference/own_regression.py`

> Opis metody: [[Metody regresyjne]]

Metoda własna dla regresji: [[#OwnRegression]] — regresyjny GLEE, w którym rozrzut wyjść
drzew startuje od wartości policzonej na danych uczących (out-of-bag). Metoda własna dla
klasyfikacji: [[own]].

## OwnRegression
Dziedziczy po [[glee_regression#GleeRegression]]. Nazwa:
`OWNREG_toob{t_oob}_pi{pi}_d{delta}` (albo `_ds{delta_std}`) + przyrostki kolejności
i kalibracji (`fpc = false` wymaga `name` w configu, jak w `glee_reg`).

Pomysł: oszacowanie rozrzutu wyjść drzew po kilku drzewach jest bardzo niepewne, więc
liczenie zaczyna się już przed inferencją. Próbka testowa startuje tak, jakby miała już
`t_oob` wyjść o wariancji `sigmaoob_2`, i dokłada do nich wyjścia swoich drzew.
`t_oob = 0` → [[glee_regression#GleeRegression]] z tym samym `t_min`.

## scaled_normal_paths
```python
def scaled_normal_paths(T, variances, seed=CALIB_SEED) -> (S, D)
```
[[calibration#calib_paths]], każda ścieżka przeskalowana wariancją losowaną z `variances`
(tryb `calibrate = "normal"`).

## own_level
```python
def own_level(pi, multiplier, S, D, t_oob, sigmaoob_2, delta) -> float
```
`pi_adj` dla `OwnRegression` ([[calibration#Kalibracja poziomu]]) na ścieżkach `(S, D)`
w jednostkach celu: [[calibration#oob_paths]]`(standardize=False)` albo
[[#scaled_normal_paths]]. Inaczej niż w `glee_reg` nie najgorszy przypadek, tylko
**średnia** po próbkach przy rzeczywistych `delta`, `t_oob`, `sigmaoob_2`. Najgorszy
przypadek po `sigma` przekreślałby wartość startową, która z założenia działa średnio.

### OwnRegression — konstruktor
```python
OwnRegression(pi=0.99, delta=None, delta_std=None, t_oob=5.0, t_min=None, fpc=True,
              n_prior=20000, name=None, order="fixed", seed=None, calibrate="oob",
              n_calib=CALIB_ROWS)
```
`t_oob`: liczba `≥ 0` (`bool` i napisy → `ValueError`). `t_min` domyślnie `15`
(`DEFAULT_T_MIN`) dla każdego `pi`: tyle co `min_votes` GLEE przy `pi ≤ 0,99`, ale bez
podnoszenia do 30 / 45 przy wyższym `pi` jak w `glee_reg`. Mniej niż 2 się nie da
([[regression#normal_multiplier]]); agreement config ma wariant `_tmin2`.

### OwnRegression._fit
Las jest już związany i sprawdzony ([[base#InferenceMethod.fit]]), więc wartość startowa
liczona jest przed `super()._fit(data)`, który z niej korzysta:
1. Dla `t_oob > 0`: `variances` = wariancje z [[calib_data#oob_variance_stats]] dla
   `n_prior` próbek uczących, `sigmaoob_2 = median(variances)`. Brak `X_train` albo próbek
   z dwoma drzewami OOB → `ValueError`.
2. `super()._fit(data)` — wyjścia OOB do kalibracji, `delta`, `pi_adj`, mnożniki i próg
   ([[regression#sum_sq_threshold]] uwzględnia `t_oob`, `sigmaoob_2`).

### OwnRegression._multiplier
Odziedziczony z `GleeRegression`: [[regression#normal_multiplier]] (kwantyl normalny,
poprawka na populację skończoną przy `fpc = True`).

### OwnRegression._calibrated_pi
`t_oob = 0` → kalibracja `GleeRegression` (najgorszy przypadek po skali,
[[regression#_worst_case_pi]]); inaczej [[#own_level]] na ścieżkach trybu `calibrate`
([[#scaled_normal_paths]] albo [[regression#_oob_paths]]). Wynik jest liczony raz na las
([[memo#forest_memo]], klucz: `calibrate`, `pi`, `t_min`, `fpc`, `t_oob`, `sigmaoob_2`,
`delta` i [[memo#array_key]] danych kalibracji), więc wariant `_rand` dzieli go
z wariantem o stałej kolejności.

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### OwnRegression — GLEE z wartością startową rozrzutu z OOB

`glee_reg` szacuje rozrzut wyjść tylko z `t` odpytanych drzew. Metoda własna zaczyna to
liczenie na danych uczących:

1. **Trening.** Dla każdej z `n_prior` losowych próbek uczących `x_i` biorę drzewa, które
   jej nie widziały (out-of-bag, ok. `T/e`), i liczę wariancję ich wyjść `s_i^2`
   (`ddof = 1`). Drzewa, które widziały `x_i`, zaniżyłyby rozrzut (głębokie liście zwracają
   prawie `y_i`); drzewa OOB zachowują się jak przy próbce testowej. Każda próbka ma własną
   średnią, więc `s_i^2` mierzy tylko niezgodność drzew, a nie zmienność `y` między
   próbkami.
2. `sigmaoob_2 = median(s_i^2)`. Mediana, a nie średnia: odporna na próbki, na których
   drzewa bardzo się nie zgadzają.
3. **Inferencja.** Dla próbki testowej:

   ```
   sigma_t^2 = (t_oob * sigmaoob_2 + S_t) / (t_oob + t - 1)
   ```

   `S_t` to suma kwadratów odchyleń jej `t` wyjść od ich średniej (Welford, od zera).
   `t_oob * sigmaoob_2` działa jak suma kwadratów `t_oob` wyjść przeniesiona z treningu.
   W kodzie nie jest dodawana w pętli, tylko odejmowana od progu
   ([[regression#Warunek stopu jako próg sumy kwadratów|regression: Warunek stopu jako próg sumy kwadratów]]),
   więc koszt inferencji jest taki sam jak w `glee_reg`.

- `t_oob` nie jest liczbą drzew ani próbek użytych w treningu, tylko wagą wartości
  startowej w wyjściach drzew: przy `t = t_oob + 1` start i własne wyjścia próbki ważą
  tyle samo. `t_oob → inf`: stałe `sigma = sqrt(sigmaoob_2)`, czyli brak adaptacji (każda
  próbka staje po tej samej liczbie drzew).
- `t_oob = 0` to dokładnie `GleeRegression` z tym samym `t_min` (reguła i kalibracja),
  przy domyślnym `t_min = 15` i `pi ≤ 0,99` to domyślny `glee_reg`, więc agreement config
  nie ma tego wariantu. Z `t_min = 2` kalibracja najgorszego przypadku daje zwykle
  `pi_adj = 1`, czyli pełny las (`reg_check`, `reg_outliers`, `reg_hard_nonlinear`,
  depth 5).
- Kwantyl jest normalny, jak w GLEE: niepewności samego `sigma_t` nie uwzględnia (wcześniej
  t-Studenta, [[Decyzje projektowe#own_reg: GLEE z wartością startową z OOB zamiast a priori odwrotnego chi-kwadrat|decyzja]]);
  `pi_adj` z kalibracji to wyrównuje.
- `n_prior`: ile losowych próbek uczących użyć do mediany (`None` = wszystkie). Wpływa
  tylko na dokładność `sigmaoob_2`, a kosztuje tylko w `fit`.
- Tablica mnożników nie zależy od danych; po każdym treningu lasu liczona jest od nowa
  tylko liczba `sigmaoob_2`.
