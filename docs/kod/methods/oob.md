---
tags: [moduł, methods, kalibracja]
źródło: src/methods/oob.py
aliases: [oob.py, out-of-bag]
---

# oob — `src/methods/oob.py`

Predykcje **out-of-bag** na danych uczących lasu: dla każdej próbki uczącej głosują tylko
drzewa, które jej nie widziały (nie było jej w ich bootstrapie). Dane kalibracyjne dla
[[hyper#Hyper]], [[own#Own]], [[margin#MarginEarlyStop]] i [[own_regression#OwnRegression]] przy
`calib = "oob"`. Alternatywa: [[validation]].

## sample_rows
```python
def sample_rows(rf, X_train, n_max=None, seed=0) -> IntArray
```
Wybiera wiersze `X_train` do kalibracji:
1. Las musi mieć `bootstrap=True` (inaczej nie ma OOB) → inaczej `ValueError`.
2. Liczba wierszy `X_train` musi się zgadzać z `rf._n_samples` (to muszą być **te same**
   dane, na których uczono las).
3. `n_max is None` albo `>= n` → wszystkie wiersze; inaczej `n_max` losowych (bez
   zwracania, `seed`), posortowanych rosnąco.

## oob_predictions
```python
def oob_predictions(rf, X_train, rows) -> Iterator[(oob, pred)]
```
Generator: dla każdego drzewa (kolejność `rf.estimators_`) zwraca
- `oob` — pozycje w `rows`, których drzewo nie widziało,
- `pred` — predykcje drzewa dla tych próbek (indeksy klas albo wartości w regresji).

Jak:
- indeksy bootstrapu: `rf._get_estimators_indices()` (generator sklearn, nie trzyma
  wszystkich naraz) albo `rf.estimators_samples_` w starszych wersjach,
- `np.bincount(in_bag, minlength=n)[rows] == 0` → próbki spoza bootstrapu,
- drzewa z [[base#fast_trees]] albo [[base#fast_reg_trees]] zależnie od typu lasu.

## oob_votes
```python
def oob_votes(rf, X_train, n_prior=None, seed=0) -> IntArray
```
Macierz `votes[n, i]` = ile drzew OOB dla próbki `n` głosuje na klasę `i`. Suma w wierszu
to liczba drzew OOB dla próbki (ok. `0.37 T`), **nie** `T`. Używa [[#sample_rows]]
i [[#oob_predictions]]. Wejście dla [[hyper#prior_from_votes]] / [[hyper#pair_prior]].

## oob_variances
```python
def oob_variances(rf: RandomForestRegressor, X_train, n_max=None, seed=0) -> FloatArray
```
Dla regresji: wariancja (mianownik `n - 1`) wyjść drzew OOB każdej próbki. Liczona
**online algorytmem Welforda** (`count`, `mean`, `S` aktualizowane drzewo po drzewie),
więc nie trzyma macierzy wszystkich wyjść. Zwraca tylko próbki z ≥ 2 drzewami OOB.
Wrapper na [[#oob_variance_stats]] (bez stopni swobody).

## oob_variance_stats
```python
def oob_variance_stats(rf, X_train, n_max=None, seed=0) -> (variances, dof)
```
Jak wyżej, plus stopnie swobody `m - 1` (`m` — liczba drzew OOB próbki). Wejście
[[own_regression#fit_variance_prior]] (`nu0 = "auto"`) i mediany `sigma0_2` w [[own_regression#OwnRegression]].

## oob_outputs
```python
def oob_outputs(rf: RandomForestRegressor, X_train, n_max=None, seed=0) -> FloatArray
```
Macierz `out[n, i]` (`float32`, `n × T`) = wyjście drzewa `i` dla próbki uczącej `n`, gdy
drzewo jej nie widziało, inaczej `NaN`. Dla próbki testowej każde drzewo jest out-of-bag,
więc wiersz to próbka z rozkładu wyjść drzew w danym punkcie. Wejście kalibracji
`calibrate = "oob"` ([[calibration#oob_paths]], [[calibration#scale_grid]]).
