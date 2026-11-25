---
tags: [moduł, methods, metoda]
źródło: src/methods/glee.py
aliases: [glee.py, GLEE]
---

# glee — `src/methods/glee.py`

**GLEE** — Gaussian Lazy Ensemble Evaluation (Basilico i in., COMET, ICDM 2011,
rozdz. II-C). Stop, gdy **dolna granica przedziału ufności** dla odsetka głosów lidera
(w pojedynku z drugą klasą) przekroczy 0.5. Przedział zakłada losową próbę drzew, więc
domyślna kolejność to `random`.

## alpha_from_pi
```python
def alpha_from_pi(pi) -> float
```
`round(1 - pi, 12)` — bez szumu (`1 - 0.99` daje `0.010000000000000009`, co zmieniałoby
[[#default_min_votes]]).

## default_min_votes
```python
def default_min_votes(alpha) -> int
```
Minimalna liczba głosów przed stopem z artykułu: `15` dla `alpha ≥ 1e-2`, `30` dla
`≥ 1e-3`, inaczej `45` (dla pośrednich wartości — ostrzejsza). Używana też przez
[[regression#GleeRegression]].

## glee_table
```python
def glee_table(T, alpha, min_votes=None, fpc=True, one_sided=True) -> IntArray
```
`threshold[t_2]` = najmniejsze `t_1`, przy którym wolno przerwać (`T + 1`: nigdy).
1. `z` = kwantyl normalny `1 - alpha` (jednostronnie) albo `1 - alpha/2`.
2. Siatka `t_2 ∈ [0, T//2]` × `t_1 ∈ [0, T]`, `n = t_1 + t_2`, `p = t_1 / n`.
3. Połowa szerokości przedziału `delta = z * sqrt(p(1-p)/n)`.
4. `fpc` — poprawka na populację skończoną `sqrt((T-n)/(T-1))`, gdy `n > 0.05 T`
   (losujemy drzewa bez zwracania ze skończonego lasu).
5. Stop, gdy `n >= min_votes`, `n <= T` i `p - delta > 0.5`. `nan` (np. `alpha=0`) → brak
   stopu.
6. Dla każdego `t_2` pierwsze `t_1` spełniające warunek (`argmax`) albo `T + 1`.

Tablica ma tylko `T//2 + 1` wierszy — druga klasa nie może mieć więcej niż połowy głosów.

## Glee
[[base#SequentialPruning]]; nazwa `GLEE_pi{pi}` + przyrostek kolejności (domyślnie
`_rand`).

### Glee — konstruktor
```python
Glee(pi=0.99, min_votes=None, fpc=True, one_sided=True, name=None, order="random", seed=0)
```
`pi ∈ (0.5, 1]`, `min_votes ≥ 1`. `seed=0` → powtarzalne wyniki przy kolejności losowej.

### Glee.fit
`super().fit(rf)` + `threshold = glee_table(T, alpha, …)`. Nie potrzebuje danych —
tylko liczby drzew.

### Glee._stop_batch / _stop_one
[[base#stop_pair]] / [[base#stop_pair_one]] — reguła patrzy tylko na lidera i drugą klasę.

Zobacz też: [[own#merge_glee]] (łączenie z HYPER).
