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

## Interval
`"wald"` (artykuł) | `"exact"` — przedział Cloppera-Pearsona, **sugestia własna**
(przyrostek nazwy `_cp`, `INTERVAL_SUFFIX`). Przy jednomyślnych głosach przedział Walda
ma szerokość 0, więc o stopie decyduje samo `min_votes`; przedział dokładny daje minimum
z poziomu ufności (6 drzew przy `alpha = 0.02`).

## default_min_votes
```python
def default_min_votes(alpha, interval="wald") -> int
```
Minimalna liczba odpytanych drzew przed stopem. `"wald"`: wartość z artykułu (rozdz. II-C,
dobrana tam symulacją) — `15` dla `alpha ≥ 1e-2`, `30` dla `≥ 1e-3`, inaczej `45` (dla
pośrednich wartości — ostrzejsza). `"exact"`: `1`. Używana też przez
[[regression#GleeRegression]] (`t_min`).

## glee_table
```python
def glee_table(T, alpha, min_votes=None, fpc=True, one_sided=True, interval="wald") -> IntArray
```
`threshold[t_2]` = najmniejsze `t_1`, przy którym wolno przerwać (`T + 1`: nigdy).
`min_votes` dotyczy tu `n = t_1 + t_2`; [[#Glee]] i [[own#Own]] liczą tablicę
z `min_votes = 1`, a minimum sprawdzają na wszystkich odpytanych drzewach.
1. `z` = kwantyl normalny `1 - alpha` (jednostronnie) albo `1 - alpha/2`.
2. Siatka `t_2 ∈ [0, T//2]` × `t_1 ∈ [0, T]`, `n = t_1 + t_2`, `p = t_1 / n`.
3. Połowa szerokości przedziału `delta = z * sqrt(p(1-p)/n)`.
4. `fpc` — poprawka na populację skończoną `sqrt((T-n)/(T-1))`, gdy `n > 0.05 T`
   (losujemy drzewa bez zwracania ze skończonego lasu).
5. Stop, gdy `n >= min_votes`, `n <= T` i `p - delta > 0.5`. `nan` (np. `alpha=0`) → brak
   stopu.
6. Dla każdego `t_2` pierwsze `t_1` spełniające warunek (`argmax`) albo `T + 1`.

`interval="exact"`: zamiast kroków 3–5 stop, gdy `t_1 > 0` i
`P(Bin(n, 1/2) >= t_1) < alpha` (dolna granica jednostronnego przedziału
Cloppera-Pearsona > 0.5), bez FPC.

Tablica ma tylko `T//2 + 1` wierszy — druga klasa nie może mieć więcej niż połowy głosów.

## Glee
[[base#SequentialPruning]]; nazwa `GLEE_pi{pi}` + `_cp` dla `interval="exact"` +
przyrostek kolejności (domyślnie `_rand`).

### Glee — konstruktor
```python
Glee(pi=0.99, min_votes=None, fpc=True, one_sided=True, name=None, order="random", seed=0,
     interval="wald")
```
`pi ∈ (0.5, 1]`, `min_votes ≥ 1`, `interval` z [[#Interval]]. `seed=0` → powtarzalne wyniki przy kolejności losowej.

### Glee.fit
`super().fit(rf)`, `n_min = min_votes` (albo [[#default_min_votes]]) i
`threshold = glee_table(T, alpha, 1, …)`. Nie potrzebuje danych — tylko liczby drzew.

### Glee._stop_batch / _stop_one
[[base#stop_pair]] / [[base#stop_pair_one]] — przedział patrzy tylko na lidera i drugą
klasę; do tego suma głosów (wszystkie odpytane drzewa, jak w artykule) `>= n_min`.

Zobacz też: [[own#Own]] (`glee=True`: alternatywa z HYPER).
