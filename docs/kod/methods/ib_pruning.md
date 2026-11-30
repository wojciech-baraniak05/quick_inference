---
tags: [moduł, methods, metoda]
źródło: src/methods/ib_pruning.py
aliases: [ib_pruning.py]
---

# ib_pruning — `src/methods/ib_pruning.py`

> Opis metody: [[Metoda IB pruning]]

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

### table_shape
```python
def table_shape(T, l) -> tuple[int, ...]
```
`(T//2 + 1, T//3 + 1, …, T//l + 1)` — kształt tablicy progów. Głosy posortowane malejąco
o sumie `≤ T` spełniają `i · t_i ≤ T`, więc odczyt nigdy nie wychodzi poza tablicę.

### sorted_rests
```python
def sorted_rests(T, l) -> Iterator[tuple[int, ...]]
```
Malejące krotki `(t_2, …, t_l)`, dla których istnieje stan z liderem `t_1 ≥ t_2` i sumą
`≤ T`, czyli `2·t_2 + t_3 + … + t_l ≤ T` — dokładnie komórki tablicy, które da się
odczytać. Rekurencyjnie, z budżetem pozostałych głosów.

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

`lru_cache` zapamiętuje stany — bez tego koszt byłby wykładniczy. Rywale `t[1:]` są
w każdym stanie posortowani malejąco (też w stanach następnych), więc permutacje tego
samego stanu dzielą jeden wpis w cache (patrz [[#win_probability(t, T) i p_same(t, T)]]).

### p_same
```python
def p_same(t, T) -> float
```
Wzór (8) z artykułu: P(klasa prowadząca w `t` wygra też po wszystkich `T` głosach).
Sortuje `t` malejąco (lider na pozycji 0, rywale malejąco, jak zakłada rekurencja) i woła
[[#win_probability]]. Podnosi limit rekurencji do `3T + 100` (głębokość ~`T`).

### generate_table
```python
def generate_table(T, l, pi) -> Path
```
Liczy tablicę progów i zapisuje `.npz`:
1. `threshold` o kształcie [[#table_shape]], wypełniona `T + 1` („nigdy nie przerywaj”).
2. Dla każdej krotki pozostałych klas `rest = (t_2 ≥ … ≥ t_l)` z [[#sorted_rests]] (tylko
   stany możliwe) szuka najmniejszego `t_1 ≥ t_2`, dla którego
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
`lru_cache` na wczytanie pliku `.npz` → `(prog, pi, T, l)`. Każdy plik czytany raz na proces.

### table_info
```python
def table_info(table) -> (T, l)
```
Parametry, z którymi policzono tablicę z pliku (klucze `T`, `l`); `fit` porównuje je z lasem.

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
4. Tablica z pliku: `T`, `l` z pliku ([[#table_info]]) muszą się zgadzać z lasem.
5. Każda tablica (też podana wprost): kształt musi być równy [[#table_shape]]`(T, l)`;
   tablica w dawnym formacie `(T+1,)^(l-1)` → `ValueError` z podpowiedzią, żeby ją przeliczyć.

### IBPruning._stop_batch / _stop_one
`pair` → [[base#stop_pair]] / [[base#stop_pair_one]], inaczej [[#stop_ib]] /
[[#stop_ib_one]].

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

Model i rekurencja są opisane w [[Metoda IB pruning]]. Tutaj to, co
dotyczy kodu.

### win_probability(t, T) i p_same(t, T)

`win_probability(t, T)` to prawdopodobieństwo, że klasa na pozycji 0 **ściśle** wygra po `T`
głosach, jeśli dotychczasowe głosy to `t`. W modelu urny Polyi następny głos trafia do
klasy `i` z prawdopodobieństwem `(t[i] + 1) / (sum(t) + l)`, więc wynik dla stanu `t`
składa się z wyników stanów o jeden głos dalej. `lru_cache` sprawia, że każdy stan jest
liczony raz.

`p_same(t, T)` to wzór (8) z artykułu: prawdopodobieństwo, że klasa prowadząca w `t`
wygra też pełne głosowanie. Sortuje `t` malejąco, żeby klasa prowadząca była na pozycji
0.

**Rywale posortowani w każdym kroku.** Przy jednostajnym a priori klasy 1..l-1 są
nierozróżnialne: wagi gałęzi `(t_i + 1) / (sum(t) + l)` i warunek końcowy
`t[0] > max(t[1:])` nie zależą od kolejności rywali, więc (indukcja od warstwy `T`)
`win_probability((t0, *rest))` jest takie samo dla każdej permutacji `rest`. Dlatego
`win_probability` sortuje rywali także w stanach następnych: np. `(1, 0, 1)` staje się
`(1, 1, 0)` i jest liczone raz, a obie gałęzie dodają swoje wagi. Klasa 0 zostaje na
miejscu — to klasa, dla której liczymy szansę, nie musi w trakcie rekurencji prowadzić.
Liczba stanów spada ok. `(l-1)!` razy (dla `l = 2` bez zmian):

| | stany bez sortowania | z sortowaniem |
|---|---|---|
| `T = 101`, `l = 4` | 4,78 mln | 0,84 mln |
| `T = 101`, `l = 5` | 101 mln | ok. 4,9 mln |
| `T = 501`, `l = 3` | 21,2 mln | 10,6 mln |

Tablice wychodzą identyczne (różnice `p` rzędu `1e-16`, kolejność sumowania). W HYPER ta
sztuczka nie działa (a priori odróżnia klasy), ale `hyper_table` i tak nie używa tej
rekurencji.

Dwie rzeczy techniczne:

- głębokość rekurencji to ok. `T`, dlatego `p_same` podnosi `sys.setrecursionlimit`,
- cache trzyma wszystkie odwiedzone stany (dla `T = 501`, `l = 3` ok. 10,6 mln, szacunkowo
  ponad 2 GB pamięci), dlatego `generate_table` na końcu woła `cache_clear()`.

### Dlaczego tablica ma l - 1 wymiarów

Przy ustalonych głosach pozostałych klas `P(t, T)` rośnie z liczbą głosów klasy
prowadzącej. Zamiast pełnej tablicy `(T+1)^l` wartości prawda/fałsz wystarczy próg:

```
threshold[t_2, ..., t_l] = najmniejsze t_1, dla którego P(t, T) >= pi
                      (T + 1, jeśli przy tych t_2..t_l nie da się przerwać)
```

gdzie `t_1 >= t_2 >= ... >= t_l` to głosy **posortowane malejąco**. Z sortowania i sumy
`≤ T` wynika `t_i ≤ T // i`, więc tablica ma kształt `(T//2+1, …, T//l+1)` (dla `T = 501`,
`l = 3`: 251 × 168 zamiast 502 × 502). `generate_table` wypełnia tylko komórki z
[[#sorted_rests]]; pozostałe zostają na `T + 1` i nigdy nie są czytane. Dlatego przed
odczytem głosy trzeba posortować:

- `stop_ib_one(votes, threshold)`: jedna próbka, zwykłe `sorted`,
- `stop_ib(votes, threshold)`: wiele próbek naraz, `votes` o kształcie `(n, l)`.

Typ tablicy to najmniejszy typ całkowity mieszczący `T + 1` (`np.min_scalar_type`).

### Skąd IBPruning bierze tablicę

```python
IBPruning(pi=0.98)                    # plik T{T}_L{l}_pi98.npz dobierany w fit() do lasu
IBPruning(table="T501_L2_pi98.npz")   # konkretny plik (ścieżka względem data/tablice/)
IBPruning(threshold, pi=0.98)              # gotowa tablica
```

W pierwszym wariancie `T` i `l` są znane dopiero w `fit()`, więc tam jest szukany plik;
gdy go nie ma, komunikat błędu podaje gotowe wywołanie `generate_table`. `fit()` zawsze
sprawdza, że tablica pasuje do lasu: `T` i `l` zapisane w pliku oraz kształt
`table_shape(T, l)` (z samego kształtu nie da się odczytać `T`, bo `T` i `T + 1` mogą dać
ten sam `T // 2`).

Pliki są wczytywane raz (`_load_npz` z `lru_cache`), więc kolejne lasy o tym samym
rozmiarze dzielą tę samą tablicę w pamięci. Nie należy jej modyfikować.

`pi_tag(pi)` zamienia poziom ufności na tekst do nazw plików i metod: `0.98 -> "98"`,
`0.995 -> "99.5"`. Używają go też HYPER i GLEE do domyślnych nazw.

### multiclass = "pair"

`IBPruning(pi=0.98, multiclass="pair")` przy każdej liczbie klas wczytuje tablicę binarną
`T{T}_L2_pi98.npz` i stosuje regułę pary ([[base#Reguła dla pary lider – druga klasa]]). Tablica binarna ma już potrzebny
format (`threshold[t_2]` = najmniejsze `t_1`), więc nie trzeba liczyć nic nowego, a metoda
działa dla zbiorów, dla których tablica `l`-klasowa jest niewykonalna (4 i więcej klas
przy 501 drzewach). Dla dwóch klas `"pair"` i `"full"` dają to samo.
