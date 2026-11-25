---
tags: [moduł, methods, metoda, własne]
źródło: src/methods/own.py
aliases: [own.py, OWN, metody własne]
---

# own — `src/methods/own.py`

Metoda własna dla klasyfikacji: [[#Own]] — HYPER z a priori zmieszanym z jednostajnym,
opcjonalnie z regułą GLEE. Metoda własna dla regresji: [[own_regression]].

## merge_glee
```python
def merge_glee(threshold, glee_threshold, pair: bool) -> IntArray
```
Tablica reguły „HYPER **lub** GLEE”: w każdej komórce mniejszy z dwóch progów głosów
lidera (stop, gdy którakolwiek reguła pozwala).
- `pair=True` (format [[hyper#pair_table]]): `t_2` to po prostu indeks kolumny,
- `full` (format [[hyper#hyper_table]]): `t_2` = największe głosy poza liderem
  (`np.indices(...).max(axis=0)`).
- `glee_threshold` ma `T//2 + 1` elementów; dla większych `t_2` próg GLEE = `T + 1`.

## Own
Dziedziczy po [[hyper#Hyper]]. Nazwa: `OWN_lam{lam}_pi{pi}` + `_glee` + `_pair` +
`_mass` + `_val` + przyrostek kolejności.

A priori: `lam * P_OOB + (1 - lam) * P_jednostajny`
- `lam = 1` → zwykły HYPER,
- `lam = 0` → IB pruning ([[ib_pruning]]).

### Own — konstruktor
```python
Own(pi=0.99, lam=0.5, glee=False, pi_glee=None, min_votes=None, n_prior=20000,
    smooth=5, name=None, order="fixed", seed=None, multiclass="full", calib="oob",
    smooth_mode="mean")
```
Waliduje `lam ∈ [0, 1]`, `pi_glee ∈ (0.5, 1]` (gdy `glee=True`; domyślnie `pi_glee = pi`),
`min_votes ≥ 1`. Reszta parametrów jak w `Hyper`.

### Own._adjust_prior
Nadpisuje hak z `Hyper`: miesza a priori z danych z [[hyper#uniform_prior]] (w formacie
`full` albo `pair`).

### Own._adjust_threshold
Bez `glee` — tablica bez zmian. Z `glee` — [[glee#glee_table]] dla `pi_glee` i
[[#merge_glee]].
