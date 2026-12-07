---
tags: [moduł, methods, metoda, własne, regresja]
źródło: src/quick_inference/own_regression.py
aliases: [own_regression.py]
---

# own_regression — `src/quick_inference/own_regression.py`

> Opis metody: [[Metody regresyjne]]

Metoda własna dla regresji: [[#OwnRegression]] — regresyjny IB pruning z informatywnym
a priori wariancji wyjść drzew. Metoda własna dla klasyfikacji: [[own]].

## OwnRegression
Dziedziczy po [[regression#SequentialRegression]]. Nazwa:
`OWNREG_nu{nu0}_pi{pi}_d{delta}` (albo `_ds{delta_std}`) + przyrostki kolejności
i kalibracji; `nu0 = "auto"` → `nuEB`.

Pomysł: oszacowanie wariancji wyjść drzew po kilku drzewach jest bardzo niepewne; a priori
dodaje `nu0` pseudoobserwacji o wariancji `sigma0_2`. `nu0 = 0` → reguła wycofanego
[[archive#IBRegression]].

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
OwnRegression(pi=0.99, delta=None, delta_std=None, nu0="auto", t_min=None, n_prior=20000,
              name=None, order="fixed", seed=None, calibrate="oob", n_calib=CALIB_ROWS)
```
`nu0 = "auto"` albo liczba `≥ 0` (`nu0_spec`; `self.nu0` ustala `fit`). `t_min`
domyślnie `2`: przy `t = 1` `S_1 = 0`, więc decyzja `c[1] * sigma0 <= delta` nie zależy od
danych — staje każda próbka albo żadna.

### OwnRegression._fit
Las jest już związany i sprawdzony ([[base#InferenceMethod.fit]]), więc a priori liczone jest
przed `super()._fit(data)`, który z niego korzysta:
1. Dla `nu0 != 0`: `variances`, `dof` =
   [[calib_data#oob_variance_stats]] dla `n_prior` próbek; `nu0 = "auto"` → `nu0`, `sigma0_2` z
   [[#fit_variance_prior]], liczba → `sigma0_2 = median(variances)`. Brak `X_train` albo
   próbek z dwoma drzewami OOB → `ValueError`.
2. `super()._fit(data)` — wyjścia OOB do kalibracji, `delta`, `pi_adj`, mnożniki i próg
   ([[regression#sum_sq_threshold]] uwzględnia `nu0`, `sigma0_2`).

### OwnRegression._multiplier
[[regression#student_multiplier]] z `nu0` — stopnie swobody `nu0 + t - 1`.

### OwnRegression._calibrated_pi
`nu0 = 0` → [[regression#_worst_case_pi]] jak w `IBRegression` (metoda jest wtedy
identyczna z archiwalnym `ib_reg`), inaczej [[#own_level]] na ścieżkach trybu `calibrate`
([[#scaled_normal_paths]] albo [[regression#_oob_paths]]). Wynik jest liczony raz na las
([[memo#forest_memo]], klucz: `calibrate`, `pi`, `t_min`, `nu0`, `sigma0_2`, `delta`
i [[memo#array_key]] danych kalibracji), więc wariant `_rand` dzieli go z wariantem o stałej
kolejności.

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### OwnRegression — IB z a priori wariancji wyjść

Regresyjny IB szacuje rozrzut wyjść tylko z `t` odpytanych drzew. Metoda własna dokłada
wiedzę z danych uczących (wzory (10)–(11) dokumentu):

- `nu0`: siła a priori w pseudoobserwacjach (skalowany odwrotny rozkład chi-kwadrat),
- `sigma0_2`: skala a priori,
- `nu0 = "auto"` (domyślnie, nazwa `OWNREG_nuEB_...`): oba z empirycznego Bayesa jak
  w limma (`fit_variance_prior`). Wariancje wyjść out-of-bag próbek uczących `s_i^2`
  o `d_i = m_i - 1` stopniach swobody (`oob_variance_stats`) spełniają w tym modelu
  `s_i^2 / sigma0_2 ~ F(d_i, nu0)`; `(nu0, sigma0_2)` z największej wiarygodności
  (Nelder-Mead w skali log), `nu0 <= 1000`, zerowe wariancje pominięte. Na zbiorach
  `generated/regression` wychodzi `nu0` od 2,4 do 34, więc stałe 5 bywało za słabe albo
  za silne,
- `nu0` liczbą: `sigma0_2` = mediana wariancji wyjść out-of-bag (`oob_variance_stats`).

Rozrzut w warunku stopu to wariancja ważona z [[regression#Warunek stopu jako próg sumy kwadratów|regression: Warunek stopu jako próg sumy kwadratów]], a mnożnik to kwantyl
t-Studenta o `nu0 + t - 1` stopniach swobody. Cała metoda to więc `SequentialRegression`
z ustawionymi `nu0`, `sigma0_2` i `_multiplier()`; pętle są wspólne.

- `nu0 = 0` to dokładnie `IBRegression` ([[archive]]) z `t_min = 2`; z `t_min = 10` to ta sama reguła i ta sama kalibracja.
- `t_min` jest domyślnie 2. Przy `nu0 > 0` stop byłby możliwy już po pierwszym drzewie,
  ale wtedy `S_1 = 0` i warunek to `c[1] * sigma0 <= delta`: decyzja nie zależy od wyjścia
  drzewa, więc albo staje każda próbka, albo żadna.
- `n_prior`: ile losowych próbek uczących użyć do `sigma0_2` (`None` = wszystkie).
- Tablica mnożników nie zależy od danych; po każdym treningu lasu liczona jest od nowa
  tylko liczba `sigma0_2`.
