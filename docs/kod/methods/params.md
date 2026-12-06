---
tags: [moduł, methods, rdzeń]
źródło: src/quick_inference/params.py
aliases: [params.py]
---

# params — `src/quick_inference/params.py`

Walidacja parametrów konstruktorów metod i składniki ich domyślnych nazw. Nazwy metod
składa [[base#_suffix]] z tych przyrostków.

## Stałe

| Nazwa | Wartość / rola |
|---|---|
| `NAME_SUFFIX` | przyrostki domyślnych nazw metod: parametr → {wartość: przyrostek}, np. `order`: `{"fixed": "", "shuffled": "_shuf", "random": "_rand"}`; też `rivals` (`_id`), `smooth_mode` (`_mass`), `prior_balance` (`_bal`), `interval` (`_cp`), `voting` (`_soft`), `calib` (`_val`), `ranking` (`_acc`, `_norank`), `rule` (`_norm`), `calibrate` (`_ncal`, `_nocal`) |
| (multiclass) | przyrostek nie jest w `NAME_SUFFIX`, bo `k` jest dowolne: daje go [[#multiclass_suffix]] |

## Walidacja parametrów

Wspólne sprawdzenia w konstruktorach metod. `owner` to nazwa klasy na początku komunikatu
(`type(self).__name__`).

### check_choice
```python
def check_choice(owner, param, value, allowed) -> None
```
`ValueError` „`{owner}: {param} must be one of {allowed}, got {value!r}`”. Używana dla
`order`, `multiclass`, `calib`, `smooth_mode`, `prior_balance`, `interval`, `voting`, `ranking`, `rule`.

### check_pi
```python
def check_pi(owner, pi, lower=0.0, param="pi") -> None
```
Poziom ufności z przedziału `(lower, 1]`: `lower = 0` w HYPER, MARGINPI, MARGINWC
i regresji, `0.5` w GLEE
(i dla `pi_glee` w [[own#Own]]).

### check_at_least
```python
def check_at_least(owner, param, value, minimum) -> None
```
`value >= minimum`, np. `min_votes ≥ 1`, `t_min ≥ 1`.

## Nazwy i multiclass

### pi_tag
```python
def pi_tag(pi: float) -> str
```
Poziom ufności w procentach do nazw: `0.98 → "98"`, `0.995 → "99.5"`. Zaokrąglenie do
6 miejsc usuwa szum zmiennoprzecinkowy, format `:g` obcina zera. Używane w nazwach metod
(`IB_pi98`) i plików tablic ([[ib_pruning#table_path]]).

### check_multiclass
`check_multiclass(owner, value)`: `"full"`, `"pair"` albo liczba całkowita `k >= 2`
(`bool`, `0`, `1`, inne napisy → `ValueError`).

### multiclass_k
`multiclass_k(multiclass)`: `k` z ustawienia (`"pair"` → 2, `"full"` → `None`).

### top_k
`top_k(multiclass, l)`: liczba klas tablicy dla lasu o `l` klasach: `None` dla `"full"`,
inaczej `min(k, l)`.

### multiclass_suffix
`multiclass_suffix(multiclass)`: `""` dla `"full"`, inaczej `_top{k}` z ustawionym `k`
(także `"pair"` → `_top2`); nie zależy od `l`, więc metoda ma tę samą nazwę na każdym zbiorze.
