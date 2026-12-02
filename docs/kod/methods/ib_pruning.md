---
tags: [moduł, methods, metoda]
źródło: src/quick_inference/ib_pruning.py
aliases: [ib_pruning.py]
---

# ib_pruning — `src/quick_inference/ib_pruning.py`

> Opis metody: [[Metoda IB pruning]]

Statystyczny **instance-based pruning** (Hernández-Lobato, Martínez-Muñoz, Suárez,
IEEE TPAMI 2009) oraz generowanie tablic progów stopu. Model: głosy drzew jak losowanie
z **urny Polyi** z jednostajnym a priori — stop, gdy klasa prowadząca wygra pełne
głosowanie z prawdopodobieństwem ≥ `pi`.

Tablice są liczone raz i zapisywane do `src/quick_inference/tables/T{T}_L{l}_pi{pi}.npz`
(`TABLE_DIR`, stała modułu). Są danymi pakietu (`package-data` w `pyproject.toml`), więc
instalacja biblioteki zawiera je razem z kodem.

## Funkcje

### table_path
```python
def table_path(T, l, pi, table_dir=None) -> Path
```
`table_dir / f"T{T}_L{l}_pi{pi_tag(pi)}.npz"` (patrz [[base#pi_tag]]); domyślnie
`table_dir = TABLE_DIR`, odczytywane przy wywołaniu (test podmienia `TABLE_DIR`).

### table_shape
```python
def table_shape(T, l) -> tuple[int, ...]
```
Kształt tablicy progów: `(T//2 + 1, T//3 + 1, …, T//l + 1)` (patrz
[[#Kształt tablicy: t_i ≤ T/i]]).

### sorted_states
```python
def sorted_states(T, l) -> Iterator[tuple[int, ...]]
```
Krotki rywali `(t_2 ≥ … ≥ t_l)`, dla których istnieje lider `t_1 ≥ t_2` z sumą `≤ T`,
czyli `2·t_2 + t_3 + … + t_l ≤ T`. To dokładnie komórki, które odczyt kiedykolwiek czyta.
Generowane rekurencyjnie: `t_2 ≤ T // 2`, każde następne `t_k ≤ min(t_{k-1}, pozostały budżet)`.

### fit_table
```python
def fit_table(threshold, T, l) -> IntArray
```
Przycina tablicę do `table_shape(T, l)`. Przyjmuje kształt pudełka albo gęsty
`(T+1,)^(l-1)` (starsze pliki, gotowa tablica w `IBPruning(threshold=...)`); inny kształt
→ `ValueError`.

### IBTable
NamedTuple `(threshold, pi, T, l)` zwracany przez [[#load_table]]; `threshold` już w
kształcie pudełka.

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
1. `threshold` o kształcie [[#table_shape]]`(T, l)`, wypełniona `T + 1` („nigdy nie przerywaj”).
2. Dla każdej krotki rywali `rest = (t_2 ≥ … ≥ t_l)` z [[#sorted_states]] szuka
   najmniejszego `t_1 ≥ t_2`, dla którego `p_same((t_1,)+rest, T) >= pi`, i zapisuje je
   w `threshold[rest]`.
3. Czyści cache [[#win_probability]] (pamięć).
4. Zapisuje `prog` (nazwa klucza dla zgodności ze starymi plikami), `T`, `l`, `pi`, czas.

Tablica ma `l - 1` wymiarów, bo indeksem są głosy klas **poza liderem** (posortowane).

### stop_ib_one
```python
def stop_ib_one(votes, threshold) -> bool
```
Sortuje głosy malejąco; stop, gdy `t[0] >= threshold[tuple(t[1:])]`.

### _load_npz
`lru_cache` na wczytanie pliku `.npz` → [[#IBTable]] (`prog` przycięty przez
[[#fit_table]], `T`, `l`, `pi` z pliku). Każdy plik czytany raz na proces.

### load_table
```python
def load_table(table, hint="") -> IBTable
```
Ścieżka względna liczona od `src/quick_inference/tables/` (bezwzględna zostaje). Brak pliku →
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
`IB_pi{pi}` + `_top{k}` + przyrostek kolejności.

### IBPruning — konstruktor
```python
IBPruning(threshold=None, pi=None, table=None, name=None, order="fixed", seed=None, multiclass="full")
```
Trzy źródła tablicy (przynajmniej jedno wymagane):
- `threshold` — tablica podana wprost,
- `table` — plik `.npz` ([[#load_table]]), z niego też `pi` oraz `T`, `l` do sprawdzenia w `fit`,
- `pi` — tablica dobierana w `fit` do `T` i `l` lasu.

### IBPruning.fit
1. `super().fit(rf)`.
2. `l` tablicy = `self.k` = `min(k, l)` dla `multiclass = k` ([[base#top_k]], `"pair"` = 2),
   inaczej `self.l`.
3. Bez gotowej tablicy: [[#load_table]]`(table_path(T, l, pi))`; błąd podpowiada
   `generate_table(...)` i ewentualnie mniejsze `multiclass`.
4. Tablica z pliku: `T`, `l` zapisane w pliku muszą zgadzać się z lasem
   (`table is for T=…, l=…`). Z kształtu pudełka nie da się odczytać `T` (`T = 100` i `101`
   dają ten sam kształt dla `l = 2, 3`).
5. [[#fit_table]]`(threshold, T, l)`: przycięcie do pudełka; dla tablicy podanej wprost to
   jedyne sprawdzenie (kształt).

### IBPruning._stop_batch / _stop_one
[[base#stop_top]] / [[base#stop_top_one]] z `self.k` (dla `"full"` `k = l`, czyli to samo
co [[#stop_ib]] / [[#stop_ib_one]]).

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

gdzie `t_1 >= t_2 >= ... >= t_l` to głosy **posortowane malejąco**. `generate_table`
wypełnia tylko komórki z [[#sorted_states]]; pozostałe zostają na `T + 1` i nigdy nie są
czytane. Dlatego przed odczytem głosy trzeba posortować:

- `stop_ib_one(votes, threshold)`: jedna próbka, zwykłe `sorted`,
- `stop_ib(votes, threshold)`: wiele próbek naraz, `votes` o kształcie `(n, l)`.

Typ tablicy to najmniejszy typ całkowity mieszczący `T + 1` (`np.min_scalar_type`).

### Kształt tablicy: t_i ≤ T/i

Odczyt zawsze indeksuje posortowanymi głosami rywali `t_2 ≥ … ≥ t_l`, a suma wszystkich
głosów nie przekracza `T`. Lider i `k − 1` rywali przed `k`-tym mają każdy co najmniej
`t_k` głosów, więc `k · t_k ≤ T`, czyli `t_k ≤ T // k` (ograniczenie z artykułu). Tablica
ma więc kształt `(T//2+1, T//3+1, …, T//l+1)` zamiast `(T+1)^(l-1)`, a odczyt działa bez
zmian. Wcześniej tablica była gęsta i większość komórek zostawała na `T + 1`:

| | gęsta `(T+1)^(l-1)` | pudełko | osiągalne komórki ([[#sorted_states]]) |
|---|---|---|---|
| `T = 101`, `l = 4` | 1,06 mln | 45 tys. | 8,3 tys. |
| `T = 101`, `l = 6` | 11 mld | 16 mln | 198 tys. |
| `T = 501`, `l = 3` | 252 tys. | 42 tys. | 21 tys. |
| `T = 501`, `l = 4` | 127 mln | 5,3 mln | 900 tys. |

Czas generowania się nie zmienia (decyduje rekurencja `win_probability`), zmienia się
pamięć tablicy. Pełne zwarte przechowywanie samych osiągalnych komórek (tablica
jednowymiarowa i kombinatoryczny system liczbowy) dałoby jeszcze 2–80 razy mniej, ale
odczyt byłby obliczeniem zamiast zwykłego indeksowania; przy obecnych `T` i `l` nie jest
potrzebne. Pliki zapisane przed tą zmianą są gęste i [[#load_table]] je przycina.

### Skąd IBPruning bierze tablicę

```python
IBPruning(pi=0.98)                    # plik T{T}_L{l}_pi98.npz dobierany w fit() do lasu
IBPruning(table="T501_L2_pi98.npz")   # konkretny plik (ścieżka względem src/quick_inference/tables/)
IBPruning(threshold, pi=0.98)              # gotowa tablica
```

W pierwszym wariancie `T` i `l` są znane dopiero w `fit()`, więc tam jest szukany plik;
gdy go nie ma, komunikat błędu podaje gotowe wywołanie `generate_table`. `fit()` zawsze
sprawdza, że tablica pasuje do lasu: dla pliku przez zapisane w nim `T` i `l`, dla
gotowej tablicy tylko przez kształt ([[#fit_table]]).

Pliki są wczytywane raz (`_load_npz` z `lru_cache`), więc kolejne lasy o tym samym
rozmiarze dzielą tę samą tablicę w pamięci. Nie należy jej modyfikować.

`pi_tag(pi)` zamienia poziom ufności na tekst do nazw plików i metod: `0.98 -> "98"`,
`0.995 -> "99.5"`. Używają go też HYPER i GLEE do domyślnych nazw.

### multiclass = k

`IBPruning(pi=0.98, multiclass=k)` przy każdej liczbie klas wczytuje tablicę
`T{T}_L{k}_pi98.npz` (przy `l < k`: `L{l}`) i stosuje regułę lidera i `k − 1`
najsilniejszych rywali ([[base#Reguła dla lidera i k − 1 rywali|base: Reguła dla lidera i k − 1 rywali]]).
Tablica `k`-klasowa ma już potrzebny format (`threshold[t_2, …, t_k]` = najmniejsze `t_1`,
rywale malejąco), a jej pudełko `table_shape(T, k)` wystarcza, bo `j`-ty z `k` najsilniejszych
ma najwyżej `T // j` głosów. Metoda działa więc dla zbiorów, dla których tablica `l`-klasowa
jest niewykonalna (4 i więcej klas przy 501 drzewach). `"pair"` to `k = 2` (tablica binarna
`L2`, nazwa `_top2`). Dla `k >= l` wynik jest taki sam jak `"full"`.

W repozytorium są tablice `T501_L2_pi98` i `T501_L3_pi98`; `k >= 4` przy 501 drzewach
wymaga [[#generate_table]], który liczy rekurencyjnie w czystym Pythonie i **trwa bardzo
długo** ([[Ograniczenia]]).
