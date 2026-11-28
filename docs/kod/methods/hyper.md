---
tags: [moduł, methods, metoda]
źródło: src/methods/hyper.py
aliases: [hyper.py, HYPER]
---

# hyper — `src/methods/hyper.py`

**HYPER** (Soto, Suárez, Martínez-Muñoz, NIPS 2016): instance-based pruning, w którym
a priori składu „urny” (ile z `T` drzew głosuje na każdą klasę) jest **szacowane z danych**
— z głosów OOB ([[oob#oob_votes]]) albo na zbiorze walidacyjnym
([[validation#val_votes]]). Odpytywanie drzew to losowanie z urny **bez zwracania**
(model hipergeometryczny).

Przy jednostajnym a priori HYPER daje tę samą tablicę co [[ib_pruning]].

## Stałe
| Nazwa | Rola |
|---|---|
| `MAX_CELLS = 2_000_000` | limit komórek `(T+1)^(l-1)` a priori w trybie `full` |
| `SmoothMode`, `SMOOTH_MODES` | `"mean"` (jak kod autorów) / `"mass"` (sugestia własna) |
| `SMOOTH_SUFFIX` | `{"mean": "", "mass": "_mass"}` |
| `PriorBalance`, `PRIOR_BALANCES` | `"none"` (artykuł) / `"balanced"` (sugestia własna) |
| `BALANCE_SUFFIX` | `{"none": "", "balanced": "_bal"}` |

## A priori

### _nonempty_votes
Usuwa wiersze bez żadnego głosu (np. próbka bez drzew OOB). Pusto → `ValueError`.

### leader_weights
```python
def leader_weights(votes, balance="none") -> FloatArray
```
Waga każdej próbki w histogramie a priori. `"none"`: 1. `"balanced"` (**sugestia własna**):
`1 / liczba próbek o tej samej klasie prowadzącej` (`argmax` głosów), więc każda klasa
prowadząca ma tę samą masę. Po co: gwarancja `pi` jest średnią po a priori, czyli po
próbkach; na danych niezbalansowanych HYPER staje po 1 drzewie i gubi 36–60% predykcji
klasy rzadkiej pełnego lasu (`agree_full_minclass`, [[evaluation]]).

### urn_composition
```python
def urn_composition(votes: IntArray, T: int) -> IntArray
```
Przeskalowuje głosy `(n, l)` do sumy dokładnie `T` (głosy OOB mają sumę ~`0.37 T`).
**Metoda największych reszt**: `floor(T * udział)`, a brakujące `0..l-1` głosów dostają
klasy o największych częściach ułamkowych.

### smooth_valid
```python
def smooth_valid(hist, valid, size, mode="mean") -> FloatArray
```
Wygładza histogram oknem `size` (`scipy.ndimage.uniform_filter`), ale **tylko po komórkach
`valid`** (możliwych składach). Dopełnianie zerami zaniżałoby składy przy brzegu — czyli
lasy bliskie jednomyślności, najważniejsze dla wczesnego stopu.
- `count` = odsetek dozwolonych komórek w oknie,
- `"mean"`: suma w oknie / liczba dozwolonych komórek okna (jak `smooth_matrix` autorów);
  przy brzegu część masy ginie,
- `"mass"`: każda komórka rozdziela swoją masę po równo między dozwolone komórki swojego
  okna — suma histogramu się nie zmienia (sugestia własna, nie z artykułu).
- Na końcu `clip(0)`, bo filtr potrafi dać `-1e-20`, a ujemne „prawdopodobieństwo” psuje
  całą tablicę (`nan`).

### prior_from_votes
```python
def prior_from_votes(votes, T, smooth=5, smooth_mode="mean", balance="none") -> FloatArray
```
A priori dla `multiclass="full"`:
1. [[#urn_composition]] → składy `(n, l)` o sumie `T`.
2. Histogram `(T+1,)^(l-1)` indeksowany głosami klas `1..l-1` (ostatnia klasa wynika
   z sumy), przez `np.add.at` z wagami [[#leader_weights]].
3. `valid` = komórki o sumie ≤ `T`; wygładzanie [[#smooth_valid]] przy `smooth > 1`.
4. Zeruje niemożliwe komórki i normalizuje do sumy 1.

### pair_prior
```python
def pair_prior(votes, T, smooth=5, smooth_mode="mean", balance="none") -> FloatArray
```
A priori dla `multiclass="pair"`: `prior[c, T_c]` = rozkład głosów klasy `c` w pojedynku
z jej rywalem (para lider–druga klasa każdej próbki, przeskalowana do `T`). Druga klasa
bez głosów przy `l > 2` jest wybrana przypadkowo, więc nie trafia do histogramu. Każdy
wiersz wygładzany osobno (okno `(1, smooth)`), normalizowany; klasa bez próbek dostaje
rozkład jednostajny. Wagi próbek: [[#leader_weights]] (obie klasy pary dostają wagę próbki).

### uniform_prior
```python
def uniform_prior(T, l, pair=False) -> FloatArray
```
Jednostajne a priori w formacie [[#prior_from_votes]] (wszystkie składy o sumie `T`
równo) albo [[#pair_prior]]. Używane przez [[own#Own]] do mieszania.

## Tablica progów

### _leader
```python
def _leader(votes) -> (c, top, rest)
```
Dla głosów `(n, l)`: indeks lidera (`argmax`, remis → niższy indeks), jego głosy i głosy
pozostałych klas `(n, l-1)` w kolejności klas (kolumny wszystkie poza `c`).

### hyper_table
```python
def hyper_table(prior, pi) -> IntArray
```
`threshold[c, <głosy pozostałych klas>]` = najmniejsza liczba głosów lidera `c`, od której
P(pełny las zgodzi się z liderem) ≥ `pi`.

Algorytm (programowanie dynamiczne „wstecz” po liczbie odpytanych drzew `s`):
1. Warstwa `s = T`: `h(t)` = a priori; `g_c(t)` = `h(t)` tylko dla składów, w których
   klasa `c` wygrywa **ściśle** (remis = niezgodność, jak w IB). Trzymane razem w `G`
   o kształcie `(l+1, …)`: `G[c] = g_c`, `G[l] = h`.
2. Dla `s = T-1, …, 1`: stan `t` po `s` zapytaniach powstaje ze stanu `t + e_i` po `s+1`,
   gdy ostatnie drzewo głosowało na `i` — z prawdopodobieństwem `(t_i + 1)/(s + 1)`
   (losowanie bez zwracania). Liczone tylko w pudełku indeksów ≤ `s+1`; stany spoza
   warstwy zerowane.
3. Dla każdego stanu warstwy: lider `c`, `top`, `rest`.
   - *rozstrzygnięty*: przewaga lidera > `T - s` (reszta głosów nic nie zmieni),
   - *pewny*: `h > 0` i `g_c >= pi * h` (czyli P(zgodność | t) ≥ `pi`),
   - pozostałe stany są *niepewne* → `threshold[c, rest] = max(…, top + 1)`
     (`np.maximum.at`).
4. Wynik: dla każdego `rest` próg jest powyżej wszystkich niepewnych stanów.

`G` to zwykłe prawdopodobieństwa (suma `h` w warstwie = 1), więc nie ma problemu
z przepełnieniem jak przy liczbach kombinacji.

### pair_table
```python
def pair_table(prior, pi) -> IntArray
```
Dla [[#pair_prior]]: dla każdej klasy `c` wywołuje [[#hyper_table]] na urnie binarnej
(odwrócony wiersz `p[::-1]`, żeby `c` była klasą drugą — przy remisie liderem jest
w `hyper_table` klasa pierwsza) i bierze tablicę `[1]`. Na końcu wymusza `t_1 > t_2`
(`np.maximum` z `arange(1, T+2)`): przy remisie lider nie jest wyznaczony.

### stop_hyper
Stop, gdy `top >= threshold[(c, *rest.T)]` (wsadowo, przez [[#_leader]]).

### stop_hyper_pair
`np.partition` → `t_1`, `t_2`; stop, gdy `t_1 >= threshold[argmax, t_2]`.

## Hyper
[[base#SequentialPruning]] z tablicą z a priori. Nazwa: `HYPER_pi{pi}` + `_pair` +
`_mass` + `_val` + przyrostek kolejności. Przyrostki składa `_variant_suffix()`, wspólna
z [[own#Own]], która nadpisuje `_default_name` innym przedrostkiem.

### Hyper — konstruktor
```python
Hyper(pi=0.99, n_prior=20000, smooth=5, name=None, order="fixed", seed=None,
      multiclass="full", calib="oob", smooth_mode="mean", prior_balance="none")
```
Waliduje `pi ∈ (0, 1]` ([[base#check_pi]]), `multiclass`, `calib`, `smooth_mode`
i `prior_balance` ([[base#check_choice]]). Nazwa dostaje `_bal` przy
`prior_balance="balanced"`. `n_prior` — ile próbek użyć do szacowania a priori.

### _adjust_prior / _adjust_threshold
Haki dla podklas: domyślnie zwracają argument bez zmian. [[own#Own]] miesza a priori
z jednostajnym i łączy tablicę z regułą GLEE.

### Hyper.fit
1. `super().fit(rf)`.
2. Sprawdza dostępność danych: `calib="val"` wymaga `X_val`, `calib="oob"` — `X_train`.
3. `full`: `(T+1)^(l-1) > MAX_CELLS` → `ValueError` z podpowiedzią `multiclass = "pair"`.
4. Głosy: [[validation#val_votes]] albo [[oob#oob_votes]] (`n_prior` próbek).
5. `pair`: `prior = _adjust_prior(pair_prior(...))`,
   `threshold = _adjust_threshold(pair_table(...))`; `full`: to samo z
   [[#prior_from_votes]] i [[#hyper_table]].

### Hyper._stop_batch / _stop_one
[[#stop_hyper_pair]] albo [[#stop_hyper]]; wersja skalarna liczy lidera przez `argmax`
i `np.delete`.

### expected_trees
```python
def expected_trees(n_sim=2000, seed=0) -> float
```
Monte Carlo: losuje składy urny z a priori, dla każdego losową kolejność głosów,
`np.cumsum` daje głosy po każdym kroku, `_stop_batch` — pierwszy krok stopu.
Zwraca średnią liczbę odpytanych drzew. Tylko dla `multiclass="full"`.
