---
tags: [moduł, methods, metoda, własne]
źródło: src/quick_inference/own.py
aliases: [own.py]
---

# own — `src/quick_inference/own.py`

> Opis metody: [[Metoda własna OWN]]

Metoda własna dla klasyfikacji: [[#Own]] — HYPER z a priori zmieszanym z jednostajnym,
opcjonalnie z regułą GLEE. Metoda własna dla regresji: [[own_regression]].

## Own
Dziedziczy po [[hyper#Hyper]]. Nazwa: `OWN_lam{lam}_pi{pi}` + `_glee` (`_glee_cp` dla
`interval="exact"`) + `_top{k}` + `_id` + `_mass` + `_bal` + `_val` + przyrostek kolejności.

A priori: `lam * P_OOB + (1 - lam) * P_jednostajny`
- `lam = 1` → zwykły HYPER,
- `lam = 0` → IB pruning ([[ib_pruning]]).

### Own — konstruktor
```python
Own(pi=0.99, lam=0.5, glee=False, pi_glee=None, min_votes=None, n_prior=20000,
    smooth=5, name=None, order="fixed", seed=None, multiclass="full", calib="oob",
    smooth_mode="mean", interval="wald", prior_balance="none", rivals="anonymous")
```
Waliduje `lam ∈ [0, 1]`, `pi_glee ∈ (0.5, 1]` (gdy `glee=True`; domyślnie `pi_glee = pi`),
`min_votes ≥ 1`, `interval` ([[glee#Interval]]). Reszta parametrów jak w `Hyper`.

### Own._adjust_prior
Nadpisuje hak z `Hyper`: miesza a priori z danych z [[hyper#uniform_prior]] w formacie
trybu: `full` (`uniform_prior(T, l)`), `anonymous` (`uniform_prior(T, l, k)`, osobno każda
klasa) albo `identified` (`uniform_prior(T, k)` dla każdego podzbioru).

### Own._fit
[[hyper#Hyper._fit]], a przy `glee=True` dodatkowo `glee_threshold` = [[glee#glee_table]] dla
`pi_glee` z `min_votes = 1` i `glee_n_min` = `min_votes` albo [[glee#default_min_votes]].

### Own._stop_batch / _stop_one
Stop, gdy pozwala HYPER ([[hyper#Hyper]]) **albo** reguła GLEE: [[base#stop_top]] z `k = 2` na
`glee_threshold` i suma głosów `>= glee_n_min` — minimum liczy wszystkie odpytane drzewa,
jak w [[glee#Glee]]. (Wcześniej `merge_glee` łączył tablice w jedną, co wymagało minimum
liczonego na `t_1 + t_2`.)

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### Own — HYPER z a priori zmieszanym z jednostajnym

Klasa dziedziczy po `Hyper` i nadpisuje `_adjust_prior` (mieszanie a priori), a dla
`glee=True` także `fit`, `_stop_batch` i `_stop_one` (reguła GLEE obok reguły HYPER);
model urny, rekurencja i odczyt tablicy zostają bez zmian.

**A priori** (wzór (9) dokumentu):

```
P_lam(T) = lam * P_OOB(T) + (1 - lam) * P_jednostajny(T)
```

`uniform_prior(T, l)` daje rozkład jednostajny na wszystkich składach urny
o sumie `T` (dla dwóch klas `1 / (T + 1)`), a przy `multiclass = k` jednostajny rozkład
`k` klas dla każdej klasy lidera (`rivals = "anonymous"`) albo każdego podzbioru
(`"identified"`). Reguła GLEE (`glee=True`) zostaje zawsze dla pary lider – druga klasa.
`lam = 1` to HYPER (tablica identyczna), `lam = 0` to IB pruning: tablica jest taka sama
jak z pliku we wszystkich komórkach, do których głosowanie może dojść (pozostałe HYPER
zostawia z wartością 0, IB z `T + 1`; żadnej nie da się odczytać). Remis w pełnym zespole
obie metody liczą jako przegraną ([[hyper#hyper_table(prior, pi) — tablica progów|hyper: hyper_table(prior, pi) — tablica progów]]), więc dotyczy to każdej liczby klas i każdego `T`.

**Wariant rozszerzony** (`glee=True`): stop, gdy pozwala reguła HYPER **lub** GLEE.
`fit()` liczy obok tablicy HYPER-a tablicę `glee_table` (`glee_threshold`) i minimum
`glee_n_min`; `_stop_batch` to `stop_hyper(...) | (stop_top(votes, glee_threshold, 2) &
(suma głosów >= glee_n_min))`. Minimum liczy więc wszystkie odpytane drzewa, jak w `Glee`.
Wcześniej obie tablice były łączone w jedną (`merge_glee`, mniejszy próg w każdej komórce),
co działało tylko z minimum liczonym na `t_1 + t_2`. `pi_glee` (domyślnie `pi`) to poziom
ufności reguły GLEE, `min_votes` i `interval` jak w `Glee` (`interval = "exact"`: przyrostek
`_glee_cp`).

`calib="val"` działa jak w `Hyper`: `P_OOB` zastępuje a priori z głosów walidacyjnych.

`prior_balance` działa jak w `Hyper` ([[hyper#Szczegóły implementacji|hyper: Szczegóły implementacji]], przyrostek `_bal`); mieszanie z rozkładem
jednostajnym dotyczy a priori już zważonego.

Domyślne nazwy: `OWN_lam0.5_pi98`, z przyrostkami `_glee` (`_glee_cp`), `_top{k}`, `_id`,
`_mass`, `_bal`, `_val`, `_shuf`/`_rand`.
