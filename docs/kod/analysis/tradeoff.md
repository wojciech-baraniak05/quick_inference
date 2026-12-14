---
tags: [moduł, analysis]
źródło: analysis/tradeoff.py
aliases: [tradeoff.py]
---

# tradeoff — `analysis/tradeoff.py`

Porównanie metod **przy tej samej zgodności** z pełnym lasem. Metody o tym samym `pi` mają
różne gwarancje: `glee_reg` (i archiwalny `ib_reg`) trzymają `pi` dla każdej skali wyjść, `own_reg`
średnio po próbkach, klasyfikacyjny IB jest zwykle ostrożniejszy niż HYPER, a `k` w MARGIN
nie jest w ogóle związane z `pi`. Liczba drzew przy tym samym `pi` nie mówi więc, która
metoda jest tańsza.

Rodzina metod to ta sama metoda dla kilku `pi` (albo `k`): jej punkty (zgodność, koszt)
tworzą krzywą, z której odczytuje się koszt potrzebny do zadanej zgodności. Wymaga to
w configu kilku bloków `[[methods]]` tej samej metody z różnym `pi` / `k`.

`COSTS = ("trees_frac", "ms_per_sample")`.

## method_family
```python
def method_family(name) -> str | None
```
Nazwa bez parametru krzywej (`_pi<poziom>` albo `_k<k>`): `IBREG_pi98_ds0.05_rand` →
`IBREG_ds0.05_rand`, `MARGIN_k0.5_val` → `MARGIN_val`. `None` dla metod bez `pi` i `k`
(odniesienia). Pozostałe parametry (`lam`, `t_oob`, `delta`, kolejność) zostają w nazwie,
więc rozdzielają rodziny.

## family_key
```python
def family_key(name, method_type=None, params=None) -> str | None
```
Tożsamość rodziny: typ metody i JSON jej parametrów bez `pi` i `k` (`CURVE_PARAMS`), z kolumn
`method_type` i `params` pliku wyników. `None`, gdy metoda nie ma ani `pi`, ani `k`
(odniesienia). Wiersz bez `params` (plik sprzed tych kolumn) → [[#method_family]] nazwy.

## families
```python
def families(df) -> pd.Series
```
Nazwa rodziny każdego wiersza. Wiersze łączy [[#family_key]] — parametry, nie nazwa — więc
metody z ręcznymi nazwami innego kształtu trafiają do jednej rodziny, jeśli różnią się tylko
`pi` / `k`, a podobne nazwy o różnych parametrach się nie zlewają. Nazwą jest
[[#method_family]] pierwszej metody rodziny (gdy nazwa nie ma `_pi` / `_k`: typ metody),
z dopiskiem `~2`, `~3`…, gdy dwie rodziny dałyby tę samą. Używana przez [[#at_agreement]]
i [[evaluation]] (`run_metrics`, `calibrate`).

## frontier
```python
def frontier(agree, cost) -> (agree, cost)
```
Punkty niezdominowane (żaden inny nie ma mniejszego kosztu i większej zgodności),
rosnąco w obu współrzędnych. Szum między ustawieniami nie psuje interpolacji.

## cost_at
```python
def cost_at(target, agree, cost) -> (koszt, status)
```
Na [[#frontier]]:
- `"interp"` — interpolacja liniowa między sąsiednimi punktami,
- `"<="` — już najtańszy punkt ma zgodność `>= target`; koszt to górna granica,
- `"unreachable"` — żaden punkt nie osiąga `target`, koszt `NaN`.

## at_agreement
```python
def at_agreement(m, target, by=("dataset",), mode="batch", agree="agree_full",
                 costs=COSTS) -> pd.DataFrame
```
`m` z [[metrics#compute_metrics]]. Punkty krzywej to metody rodziny uśrednione po seedach
(per `by`). Wiersz na `(by..., family)`: `n_points`, `agree_min`, `agree_max`, koszty
z [[#cost_at]] i `status` (według pierwszego kosztu). Rodziny: [[#families]].
