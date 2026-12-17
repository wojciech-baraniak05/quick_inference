---
tags: [moduł, methods, metoda]
źródło: src/quick_inference/softmax.py
aliases: [softmax.py]
---

# softmax — `src/quick_inference/softmax.py`

> Opis metody: [[Metoda SOFTMAX]]

Metoda własna: stop, gdy `softmax(beta · głosy)` daje liderowi `≥ pi`. `beta` (odwrotność
temperatury) podana wprost albo kalibrowana na trajektoriach głosów tak, żeby zgodność
z pełnym lasem na zbiorze kalibracyjnym była `≥ pi`. Dziedziczy po
[[base#SequentialPruning]] (podaje `_stop_batch` i `_stop_one`).

## Stałe
| Nazwa | Rola |
|---|---|
| `Bound`, `BOUNDS` | warunek zgodności przy kalibracji: `"point"` (odsetek) / `"cp"` (granica Cloppera-Pearsona) |
| `CP_LEVEL = 0.95` | jednostronny poziom granicy przy `bound = "cp"` |
| `CALIB_SEED = 0` | generator trajektorii kalibracyjnych (urny, `order = "random"` z `calib = "val"`) |
| `NEWTON_STEPS`, `NEWTON_TOL` | limit kroków i dokładność (w skali log) [[#min_beta]] |
| `EDGE_SLACK = 1e-9` | [[#choose_beta]]: względna odległość wyniku od progu |

## Reguła

Softmax lidera `≥ pi` ⇔ `Σ_j exp(−beta (v_lider − v_j)) ≤ 1 / pi`. Składnik lidera to 1,
a remis lidera daje drugą jedynkę i sumę `≥ 2 > 1 / pi` (stąd `pi > 0,5`), więc nigdy nie
stopuje. Przewagi `v_lider − v_j` są całkowite z `0..T`, więc `_fit` liczy raz tablicę
`_weights[d] = exp(−beta d)` i predykcja nie woła `exp`: `_stop_batch` to
`_weights[lead − votes].sum(axis=1) ≤ _limit`, `_stop_one` to samo dla jednego wektora
(`_limit = 1 / pi`).

Przy `voting = "soft"` „głosy” to sumy prawdopodobieństw klas z liści drzew, więc przewagi
są rzeczywiste i tablica `_weights` nie działa. `_soft_stop(S)` liczy
`exp(−inv_temp (S.max − S)).sum(axis=1) ≤ _limit`. Wykładniki są `≤ 0`, więc nie ma
przepełnienia. Ten `exp` (`l` wartości na aktywną próbkę na krok) kosztuje mało wobec
przejścia drzewa.

### top_gaps
`top_gaps(votes) -> (n, l − 1)`: przewaga lidera nad kolejnymi klasami, rosnąco
(kolumna 0: nad drugą klasą), z [[base#top_votes]].

### min_beta
```python
def min_beta(gaps, pi) -> FloatArray
```
Najmniejsza `beta`, przy której stan stopuje: pierwiastek `Σ_j exp(−beta d_j) = (1 − pi) / pi`;
`inf` przy remisie lidera (`d_0 = 0`). Start z dolnej granicy `−ln ε / d_0` (sam
najbliższy rywal daje `ε`; dla dwóch klas to od razu wynik `logit(pi) / d`, bez iteracji).
Więcej klas: metoda Newtona na
`h(b) = −b d_0 + log(1 + Σ_{j>0} exp(−b (d_j − d_0))) − ln ε` (jeden `exp` na krok, bez
przepełnienia, bo `d_j ≥ d_0`). `h` jest wypukła i malejąca, a start leży na lewo od
pierwiastka, więc kroki zbliżają się do niego monotonicznie. Każdy wiersz kończy osobno,
gdy `h ≤ NEWTON_TOL`: ten sam stan daje ten sam wynik niezależnie od reszty partii.

## Kalibracja

### urn_trajectories
```python
def urn_trajectories(votes, T, rng) -> IntArray   # (T, n)
```
Głosy próbki (choć jeden) przeskalowane do `T` ([[hyper#urn_composition]]) to urna `T` kul;
trajektoria to jej losowa permutacja (`rng.permuted` po wierszach `(n, T)`), czyli
losowanie bez zwracania. Pozwala kalibrować na głosach OOB tak, jakby głosował cały las.

### urn_leaf_trajectories
```python
def urn_leaf_trajectories(ids, T, rng) -> IntArray   # (T, n')
```
Urny dla soft votingu. `ids[i, n]` to liść drzewa `i` dla próbki `n`, czyli wiersz tabeli
rozkładów klas z [[calib_data#oob_leaf_ids]] (`-1`: drzewo widziało próbkę). Urna próbki
z `m` drzewami OOB zawiera każde z nich `⌊T/m⌋` albo `⌈T/m⌉` razy. To metoda największych
reszt przy równych wagach, jak [[hyper#urn_composition]], więc nadwyżki trafiają do losowych
drzew. Wektorowo: losowa permutacja kolumny, liście OOB stabilnie na początek, slot `k` urny
to liść `k mod m`, a na końcu urna jest permutowana. Próbki bez drzew OOB odpadają.

### urn_scale
```python
def urn_scale(ids, T) -> FloatArray   # (n',), te same kolumny co urn_leaf_trajectories
```
Poprawka rozrzutu urny: `c = √(m (T − 1) / ((m − 1) T))`, a dla `m = 1` `c = 1`. Wariancja
populacji urny o `m` różnych wektorach (dzielnik `m`) to w oczekiwaniu `(m − 1)/m` wariancji
drzew, a populacji `T` drzew lasu `(T − 1)/T`. Po pomnożeniu odchyleń od średniej urny przez
`c` wariancje się zgadzają. Bez poprawki `beta` wychodziła średnio o ok. 2% za duża
(uzasadnienie i pomiary: [[Metoda SOFTMAX]]).

### change_points
```python
def change_points(ordered, l, pi, table=None, scale=None) -> (values, disagree, top)
```
`ordered[k, n]`: głos `k`-tego odpytanego drzewa dla próbki `n` (`-1`: brak). Przy
`table` (soft voting, `(R, l)`) `ordered[k, n]` to wiersz `table`: do głosów dodaje się
rozkład klas liścia zamiast jedynki, a pełne głosowanie to argmax sumy wszystkich wierszy.
Sumy idą w kolejności kroków, tak jak w predykcji, więc dla tych samych trajektorii stany
są bitowo równe. [[#top_gaps]] i [[#min_beta]] działają na przewagach rzeczywistych bez
zmian. `scale` (`(n,)`, tylko z `table`, [[#urn_scale]]): wkład drzewa próbki to
`S̄ + scale (wektor − S̄)`, gdzie `S̄` to średni wkład drzew jej trajektorii. Pętla trzyma
surowe sumy `S_k` i liczbę głosów `k` każdej próbki, a stan to `scale S_k + k (1 − scale) S̄`.
Pełne głosowanie się nie zmienia (`k` = wszystkie głosy daje `S_T`), a nie powstaje tabela
wektorów osobna dla każdej próbki. `scale` bez `table` → `ValueError`. Krzywa kalibracji
jednym przebiegiem:
- Próbka stopuje przy danej `beta` w pierwszym stanie z `beta* ≤ beta` ([[#min_beta]]),
  więc liczą się tylko **rekordy**: stany, w których bieżące minimum `beta*` spada (kolejne
  rekordy mają coraz mniejsze progi).
- Gdy `beta` rośnie i mija rekord `k`, próbka stopuje w nim zamiast w rekordzie `k + 1`
  (albo na końcu, ze zgodnością), więc liczba niezgodnych zmienia się o
  `zgodna[k + 1] − zgodna[k]`. Ta zmiana jest znana, gdy przychodzi rekord `k + 1`: pętla
  po krokach trzyma tylko ostatni rekord każdej próbki (`best`, `agree`) i zapisuje
  **niezerowe** zmiany. Przy 20000 próbkach i 501 drzewach to kilka tysięcy zdarzeń zamiast
  milionów rekordów (pamięć ok. 10 MB zamiast setek).
- `values`: różne progi zdarzeń rosnąco, `disagree[j]`: liczba niezgodnych od `values[j]`
  do następnego progu (suma skumulowana po zdarzeniach), `top`: największy próg rekordu
  (`-inf`, gdy nikt nie stopuje). `zgodna` = lider w stanie rekordu równy głosowaniu
  wszystkich drzew próbki (remis → niższy indeks, jak `full_voting`).

### allowed
`allowed(disagree, n, pi, bound)`: `"point"` — `disagree ≤ (1 − pi) n` (z `1e-9` na
zaokrąglenie); `"cp"` — jednostronna górna granica Cloppera-Pearsona
`Beta.ppf(CP_LEVEL, d + 1, n − d)` (`1` przy `d = n`) `≤ 1 − pi`.

### choose_beta
```python
def choose_beta(values, disagree, top, n, pi, bound="point") -> float
```
Największa `beta`, przy której zgodność spełnia [[#allowed]] dla niej i każdej mniejszej:
tuż pod pierwszym złym progiem (`/ (1 + EDGE_SLACK)`), a bez złego progu tuż nad `top`
(dalej nic się nie zmienia). Odstęp `EDGE_SLACK` trzyma wynik z dala od progu, żeby
zaokrąglenia reguły nie decydowały o stanach leżących dokładnie na nim. `0` (nigdy nie
stopuje), gdy warunku nie spełnia nawet zbiór bez stopów (`bound = "cp"` przy małym `n`)
albo nikt nie stopuje. Warunek „dla tej i każdej mniejszej `beta`” jak w
[[margin#n_trees_for_agreement]]: krzywa nie musi być monotoniczna.

### calibrate_beta
`calibrate_beta(ordered, l, pi, bound="point", table=None, scale=None)`: [[#choose_beta]] dla krzywej
[[#change_points]] trajektorii `ordered`.

## SoftmaxStop

```python
SoftmaxStop(pi=0.99, beta=None, calib="oob", n_calib=20000, bound="point",
            voting="hard", name=None, order="fixed", seed=None)
```
Walidacja: `pi ∈ (0,5; 1)`, `beta > 0`, `calib`/`bound`/`voting` z dozwolonych; `calib`
i `bound` inne niż domyślne tylko przy `beta = None`. Nazwa: `SOFTMAX_pi{pi}` + `_b{beta}`
(stała `beta`) + `_val` + `_cp` + `_soft` + przyrostek `order`. Atrybut `inv_temp`: `beta`
używana w predykcji (podana albo z kalibracji).

`voting = "soft"`: `_votes_batch` / `_votes_one` nadpisane jak w [[glee#Glee]]. Stan to
tylko sumy `S` z `predict_proba` ([[base#ActiveSet]] z `proba=True`), a stop daje reguła
`_soft_stop`. Predykcja to argmax `S`, a rozkład `S / n_used` (z [[base#ClassificationMethod]]
bez zmian).

### SoftmaxStop._fit
1. `super()._fit(data)` (drzewa, [[base#_init_order]], w tym `tree_ids`).
   Przy `voting="soft"` na baggingu modeli liniowych / MLP (członkowie [[trees#FastNet]])
   `ValueError` ([[base#ClassificationMethod._require_trees]]).
2. `inv_temp` = `beta` albo [[#_calibrate]].
3. `_weights = exp(−inv_temp · arange(T + 1))`, `_limit = 1 / pi`.

### _calibrate
Trajektorie z [[#_trajectories]], krzywa [[#change_points]] przez [[memo#forest_memo]]
z kluczem `(l, pi, array_key(trajektorii))`, a przy soft dodatkowo `("soft",
array_key(tabeli))` i (OOB) `("scale", array_key(scale))`. Warianty jednego lasu, które różnią się tylko `bound` (albo `order`
przy OOB), liczą krzywą raz. Potem [[#choose_beta]] z własnym `bound`.

### _trajectories
Zwraca `(ordered, table, scale)`: `table = None` przy hard voting, `scale` tylko przy soft
z OOB ([[#urn_scale]]).
- hard, `calib = "oob"`: [[calib_data#calibration_votes]] (`n_calib` wierszy),
  [[calib_data#nonempty_votes]], [[#urn_trajectories]]. Kolejność drzew nie gra roli
  (permutacja urny).
- hard, `calib = "val"`: [[calib_data#val_predictions]] w kolejności odpytywania
  (`_in_order`: `pred[tree_ids]` dla `fixed` / `shuffled`, `rng.permuted(pred, axis=0)`,
  czyli osobna permutacja każdej próbki, dla `random`).
- soft: [[calib_data#calibration_leaf_ids]] daje `(ids, table)`. Przy OOB z `ids` powstają
  urny [[#urn_leaf_trajectories]] z poprawką [[#urn_scale]], przy `val` `ids` idą przez
  `_in_order`.

Losowanie z `default_rng(CALIB_SEED)`, a nie z `self.rng`: strumień kolejności predykcji
(i [[base#reset_rng]]) zostaje taki sam jak bez kalibracji.
