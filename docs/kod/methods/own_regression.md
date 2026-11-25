---
tags: [moduł, methods, metoda, własne, regresja]
źródło: src/methods/own_regression.py
aliases: [own_regression.py, OWNREG, own_reg]
---

# own_regression — `src/methods/own_regression.py`

Metoda własna dla regresji: [[#OwnRegression]] — regresyjny IB pruning z informatywnym
a priori wariancji wyjść drzew. Metoda własna dla klasyfikacji: [[own]].

## OwnRegression
Dziedziczy po [[regression#SequentialRegression]]. Nazwa:
`OWNREG_nu{nu0}_pi{pi}_d{delta}` (albo `_ds{delta_std}`) + przyrostki kolejności
i kalibracji; `nu0 = "auto"` → `nuEB`.

Pomysł: oszacowanie wariancji wyjść drzew po kilku drzewach jest bardzo niepewne; a priori
dodaje `nu0` pseudoobserwacji o wariancji `sigma0_2`. `nu0 = 0` → zwykły
[[regression#IBRegression]].

## fit_variance_prior
```python
def fit_variance_prior(variances, dof) -> (nu0, sigma0_2)
```
Empiryczny Bayes jak w limma: `sigma_i^2` ma skalowany odwrotny rozkład chi^2
(`nu0`, `sigma0_2`), a wariancja próbkowa `s_i^2` o `dof_i` stopniach swobody spełnia
`s_i^2 / sigma0_2 ~ F(dof_i, nu0)`. Największa wiarygodność (Nelder-Mead na
`log nu0`, `log sigma0_2`, start `nu0 = 5`, mediana). `nu0 <= NU0_MAX = 1000` (prawie równe
wariancje dają `nu0 → inf`); zerowe wariancje pominięte; mniej niż dwie dodatnie →
`ValueError`.

## scaled_normal_paths
```python
def scaled_normal_paths(T, variances, seed=CALIB_SEED) -> (S, D)
```
[[calibration#calib_paths]], każda ścieżka przeskalowana wariancją losowaną z `variances`
(tryb `calibrate = "normal"`).

## own_level
```python
def own_level(pi, multiplier, S, D, nu0, sigma0_2, delta) -> float
```
`pi_adj` dla `OwnRegression` ([[calibration#Kalibracja poziomu]]) na ścieżkach `(S, D)`
w jednostkach celu: [[calibration#oob_paths]]`(standardize=False)` albo
[[#scaled_normal_paths]]. Inaczej niż w `ib_reg` nie najgorszy przypadek, tylko
**średnia** po próbkach przy rzeczywistych `delta`, `nu0`, `sigma0_2`. Najgorszy przypadek
po `sigma` przekreślałby a priori, które z założenia działa średnio.

### OwnRegression — konstruktor
```python
OwnRegression(pi=0.99, delta=None, delta_std=None, nu0="auto", t_min=2, n_prior=20000,
              name=None, order="fixed", seed=None, calibrate="oob", n_calib=CALIB_ROWS)
```
`nu0 = "auto"` albo liczba `≥ 0` (`nu0_spec`; `self.nu0` ustala `fit`). `t_min`
domyślnie `2`: przy `t = 1` `S_1 = 0`, więc decyzja `c[1] * sigma0 <= delta` nie zależy od
danych — staje każda próbka albo żadna.

### OwnRegression.fit
1. Dla `nu0 != 0` (i lasu regresyjnego): `variances`, `dof` =
   [[oob#oob_variance_stats]] dla `n_prior` próbek; `nu0 = "auto"` → `nu0`, `sigma0_2` z
   [[#fit_variance_prior]], liczba → `sigma0_2 = median(variances)`. Brak `X_train` albo
   próbek z dwoma drzewami OOB → `ValueError`.
2. `super().fit(...)` — wyjścia OOB do kalibracji, `delta`, `pi_adj`, mnożniki i próg
   ([[regression#sum_sq_threshold]] uwzględnia `nu0`, `sigma0_2`).

### OwnRegression._multiplier
[[regression#student_multiplier]] z `nu0` — stopnie swobody `nu0 + t - 1`.

### OwnRegression._calibrated_pi
`nu0 = 0` → [[regression#_worst_case_pi]] jak w `IBRegression` (metoda jest wtedy
identyczna z `ib_reg`), inaczej [[#own_level]] na ścieżkach trybu `calibrate`.
