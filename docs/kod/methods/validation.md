---
tags: [moduł, methods, kalibracja]
źródło: src/methods/validation.py
aliases: [validation.py]
---

# validation — `src/methods/validation.py`

> Opis: [[Opcje wspólne#calib]]; szczegóły implementacji: [[oob#Szczegóły implementacji]]

Predykcje lasu na **zbiorze walidacyjnym** — zamiennik [[oob]] dla metod z `calib = "val"`
([[hyper#Hyper]], [[own#Own]], metody MARGIN — [[margin#RankedVoting]]). Las nie widział zbioru
walidacyjnego, więc na każdą próbkę głosują **wszystkie** `T` drzew.

## val_rows
```python
def val_rows(X_val, n_max=None, seed=0) -> IntArray
```
Indeksy (rosnąco) co najwyżej `n_max` losowych wierszy; `None` = wszystkie. Pusty zbiór →
`ValueError`. Odpowiednik [[oob#sample_rows]] bez sprawdzania bootstrapu.

## _features
```python
def _features(rf, X_val, rows) -> Features
```
Wybrane wiersze jako `float32` + sprawdzenie liczby cech (w przeciwieństwie do `X_train`
w OOB, `X_val` nie musi pochodzić z danych lasu, więc trzeba to sprawdzić).

## val_votes
```python
def val_votes(rf, X_val, n_max=None, seed=0) -> IntArray
```
`votes[n, i]` = ile drzew głosuje na klasę `i` dla próbki walidacyjnej `n`; suma w wierszu
= `T`. Odpowiednik [[oob#oob_votes]].

## val_predictions
```python
def val_predictions(rf, X_val, y_val, n_max=None, seed=0) -> (pred, y)
```
- `pred[i, n]` — indeks klasy drzewa `i` dla próbki `n` (`int16`),
- `y[n]` — indeks klasy prawdziwej w `rf.classes_` (`searchsorted`).

Sprawdza zgodność długości `X_val` i `y_val`. Próbki klas, których las nie zna (nie było
ich w danych uczących), są pomijane. Odpowiednik [[margin#calibration_predictions]]
(tam `-1` oznacza drzewo, które widziało próbkę; tu takich nie ma).
