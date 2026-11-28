---
tags: [moduł, methods, metoda, własne]
źródło: src/methods/own.py
aliases: [own.py, OWN, metody własne]
---

# own — `src/methods/own.py`

Metoda własna dla klasyfikacji: [[#Own]] — HYPER z a priori zmieszanym z jednostajnym,
opcjonalnie z regułą GLEE. Metoda własna dla regresji: [[own_regression]].

## Own
Dziedziczy po [[hyper#Hyper]]. Nazwa: `OWN_lam{lam}_pi{pi}` + `_glee` (`_glee_cp` dla
`interval="exact"`) + `_pair` + `_mass` + `_bal` + `_val` + przyrostek kolejności.

A priori: `lam * P_OOB + (1 - lam) * P_jednostajny`
- `lam = 1` → zwykły HYPER,
- `lam = 0` → IB pruning ([[ib_pruning]]).

### Own — konstruktor
```python
Own(pi=0.99, lam=0.5, glee=False, pi_glee=None, min_votes=None, n_prior=20000,
    smooth=5, name=None, order="fixed", seed=None, multiclass="full", calib="oob",
    smooth_mode="mean", interval="wald", prior_balance="none")
```
Waliduje `lam ∈ [0, 1]`, `pi_glee ∈ (0.5, 1]` (gdy `glee=True`; domyślnie `pi_glee = pi`),
`min_votes ≥ 1`, `interval` ([[glee#Interval]]). Reszta parametrów jak w `Hyper`.

### Own._adjust_prior
Nadpisuje hak z `Hyper`: miesza a priori z danych z [[hyper#uniform_prior]] (w formacie
`full` albo `pair`).

### Own.fit
`Hyper.fit`, a przy `glee=True` dodatkowo `glee_threshold` = [[glee#glee_table]] dla
`pi_glee` z `min_votes = 1` i `glee_n_min` = `min_votes` albo [[glee#default_min_votes]].

### Own._stop_batch / _stop_one
Stop, gdy pozwala HYPER ([[hyper#Hyper]]) **albo** reguła GLEE: [[base#stop_pair]] na
`glee_threshold` i suma głosów `>= glee_n_min` — minimum liczy wszystkie odpytane drzewa,
jak w [[glee#Glee]]. (Wcześniej `merge_glee` łączył tablice w jedną, co wymagało minimum
liczonego na `t_1 + t_2`.)
