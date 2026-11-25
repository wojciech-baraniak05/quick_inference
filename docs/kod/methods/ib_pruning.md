---
tags: [moduł, methods, metoda]
źródło: src/methods/ib_pruning.py
aliases: [ib_pruning.py, IB pruning]
---

# ib_pruning — `src/methods/ib_pruning.py`

Statystyczny **instance-based pruning** (Hernández-Lobato, Martínez-Muñoz, Suárez,
IEEE TPAMI 2009) oraz generowanie tablic progów stopu. Model: głosy drzew jak losowanie
z **urny Polyi** z jednostajnym a priori — stop, gdy klasa prowadząca wygra pełne
głosowanie z prawdopodobieństwem ≥ `pi`.

Tablice są liczone raz i zapisywane do `data/tablice/T{T}_L{l}_pi{pi}.npz` (`TABLE_DIR` z [[data_paths]]).

## Funkcje

### table_path
```python
def table_path(T, l, pi) -> Path
```
`TABLE_DIR / f"T{T}_L{l}_pi{pi_tag(pi)}.npz"` (patrz [[base#pi_tag]]).

### win_probability
```python
@lru_cache
def win_probability(t: tuple[int, ...], T: int) -> float
```
P(klasa 0 **ściśle** wygra po `T` głosach | dotychczasowe głosy `t`) w modelu urny Polyi.
Rekurencja:
- `sum(t) == T` → `1.0`, jeśli `t[0] > max(t[1:])`, inaczej `0.0` (remis = przegrana),
- inaczej: następny głos trafia do klasy `i` z prawdopodobieństwem
  `(t_i + 1) / (sum(t) + l)`, wynik to średnia ważona `win_probability` stanów następnych.

`lru_cache` zapamiętuje stany — bez tego koszt byłby wykładniczy.

### p_same
```python
def p_same(t, T) -> float
```
Wzór (8) z artykułu: P(klasa prowadząca w `t` wygra też po wszystkich `T` głosach).
Sortuje `t` malejąco (lider na pozycji 0, mniej różnych stanów w cache) i woła
[[#win_probability]]. Podnosi limit rekurencji do `3T + 100` (głębokość ~`T`).

### generate_table
```python
def generate_table(T, l, pi) -> Path
```
Liczy tablicę progów i zapisuje `.npz`:
1. `threshold` o kształcie `(T+1,)^(l-1)`, wypełniona `T + 1` („nigdy nie przerywaj”).
2. Dla każdej malejącej krotki pozostałych klas `rest = (t_2 ≥ … ≥ t_l)`
   (`combinations_with_replacement`) szuka najmniejszego `t_1 ≥ t_2`, dla którego
   `p_same((t_1,)+rest, T) >= pi`, i zapisuje je w `threshold[rest]`.
3. Czyści cache [[#win_probability]] (pamięć).
4. Zapisuje `prog` (nazwa klucza dla zgodności ze starymi plikami), `T`, `l`, `pi`, czas.

Tablica ma `l - 1` wymiarów, bo indeksem są głosy klas **poza liderem** (posortowane).

### stop_ib_one
```python
def stop_ib_one(votes, threshold) -> bool
```
Sortuje głosy malejąco; stop, gdy `t[0] >= threshold[tuple(t[1:])]`.

### _load_npz
`lru_cache` na wczytanie pliku `.npz` → `(prog, pi)`. Każdy plik czytany raz na proces.

### load_table
```python
def load_table(table, hint="") -> (threshold, pi)
```
Ścieżka względna liczona od `data/tablice/` (bezwzględna zostaje). Brak pliku →
`FileNotFoundError` ze ścieżką względną do repo i podpowiedzią `hint`
(np. jak wygenerować tablicę).

### stop_ib
```python
def stop_ib(votes: IntArray, threshold) -> BoolArray
```
Wersja wsadowa: `-np.sort(-votes)` sortuje każdy wiersz malejąco, indeks zaawansowany
`threshold[tuple(t[:, 1:].T)]` czyta progi dla wszystkich próbek naraz.

## IBPruning
`SequentialPruning` ([[base#SequentialPruning]]) z regułą IB. Nazwa domyślna:
`IB_pi{pi}` + `_pair` + przyrostek kolejności.

### IBPruning — konstruktor
```python
IBPruning(threshold=None, pi=None, table=None, name=None, order="fixed", seed=None, multiclass="full")
```
Trzy źródła tablicy (przynajmniej jedno wymagane):
- `threshold` — tablica podana wprost,
- `table` — plik `.npz` ([[#load_table]]), z niego też `pi`,
- `pi` — tablica dobierana w `fit` do `T` i `l` lasu.

### IBPruning.fit
1. `super().fit(rf)`.
2. `l` tablicy = `2` dla `multiclass="pair"`, inaczej `self.l`.
3. Bez gotowej tablicy: [[#load_table]]`(table_path(T, l, pi))`; błąd podpowiada
   `generate_table(...)` i ewentualnie `multiclass = "pair"`.
4. Sprawdza, że rozmiar tablicy (`shape[0]-1`, `ndim+1`) zgadza się z lasem.

### IBPruning._stop_batch / _stop_one
`pair` → [[base#stop_pair]] / [[base#stop_pair_one]], inaczej [[#stop_ib]] /
[[#stop_ib_one]].
