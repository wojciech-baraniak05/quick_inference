---
tags: [moduł, methods, metoda]
źródło: src/methods/margin.py
aliases: [margin.py, MARGIN]
---

# margin — `src/methods/margin.py`

Wczesny stop oparty na **marginesie lasu** (Barbareschi, Emmanuele, DSN-W 2025). Inaczej
niż pozostałe metody: **każda próbka dostaje tę samą liczbę drzew** `N* = T (mu + k sigma)`
— pierwszych `N*` drzew z rankingu ważności. Stąd dziedziczy po [[base#FixedVoting]],
nie po `SequentialPruning`.

`Ranking`: `"mean_d_m"` (domyślny, kryterium MeanD-M), `"accuracy"`, `"none"`.

## calibration_predictions
```python
def calibration_predictions(rf, X_train, y_train, n_calib=None, seed=0) -> (pred, y)
```
Zbiór kalibracyjny z OOB:
- `pred[i, n]` — indeks klasy drzewa `i` dla próbki `n`, **`-1`** gdy drzewo widziało
  próbkę,
- `y[n]` — indeks klasy prawdziwej.

Używa [[oob#sample_rows]] i [[oob#oob_predictions]]. Zostawia tylko próbki z ≥ 2
głosującymi drzewami (margines bez jednego drzewa musi być określony). Odpowiednik dla
`calib="val"`: [[validation#val_predictions]].

## votes_from_predictions
```python
def votes_from_predictions(pred, l) -> IntArray
```
`votes[n, c]` = liczba drzew głosujących na `c` (wartości `-1` pomijane).

## vote_margin
```python
def vote_margin(votes, y) -> FloatArray
```
`(głosy klasy prawdziwej − głosy najlepszej innej klasy) / liczba głosów`. Klasa
prawdziwa jest wyłączana z konkursu przez ustawienie jej na `-1` w kopii.

## margin_stats
```python
def margin_stats(votes, y) -> (mu, sigma)
```
Średnia i odchylenie standardowe marginesu **tylko próbek poprawnie sklasyfikowanych**
przez głosowanie. Brak takich próbek → `ValueError`.

## n_trees_from_margin
```python
def n_trees_from_margin(T, mu, sigma, k) -> int
```
`N* = ceil(T (mu + k sigma))` obcięte do `[1, T]`. Sufit — zachowawczo (artykuł nie podaje
zaokrąglenia).

## margin_drop
```python
def margin_drop(pred, y, l) -> FloatArray
```
Kryterium **MeanD-M**: średni spadek marginesu próbek po usunięciu danego drzewa.
Optymalizacja: skutek usunięcia drzewa zależy tylko od klasy, na którą głosowało, więc
`drops[n, c]` liczone jest raz dla pary (próbka, klasa), a wynik drzewa `i` to średnia
`drops[voting, p[voting]]` po próbkach, na które głosuje. Drzewo bez głosów → `-inf`.

## tree_accuracy
```python
def tree_accuracy(pred, y) -> FloatArray
```
Trafność każdego drzewa na próbkach, na które głosuje (`-inf`, gdy na żadną).

## rank_trees
```python
def rank_trees(pred, y, l, ranking="mean_d_m") -> IntArray
```
Indeksy drzew od najważniejszego: `none` → kolejność lasu, `mean_d_m` →
[[#margin_drop]], `accuracy` → [[#tree_accuracy]]. Sortowanie stabilne: remisy
rozstrzyga kolejność lasu.

## MarginEarlyStop
Nazwa: `MARGIN_k{k}` + `_val`.

### MarginEarlyStop — konstruktor
```python
MarginEarlyStop(k=0.0, ranking="mean_d_m", n_calib=20000, name=None, calib="oob")
```

### MarginEarlyStop.fit
1. `super().fit(rf)`.
2. Dane kalibracyjne: [[validation#val_predictions]] (`calib="val"`, wymaga `X_val`,
   `y_val`) albo [[#calibration_predictions]] (wymaga `X_train`, `y_train`).
3. `order = rank_trees(...)`, `mu, sigma = margin_stats(...)`.
4. [[#set_k]].

### set_k
```python
def set_k(k) -> Self
```
Zmienia `k` bez ponownej kalibracji: liczy `n_star` ([[#n_trees_from_margin]])
i ustawia `voters` na pierwsze `n_star` drzew rankingu. Nazwa metody się nie zmienia.

Predykcja: [[base#FixedVoting]] na `voters`.
