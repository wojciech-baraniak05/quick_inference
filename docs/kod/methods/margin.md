---
tags: [moduł, methods, metoda]
źródło: src/quick_inference/margin.py
aliases: [margin.py]
---

# margin — `src/quick_inference/margin.py`

> Opis metody: [[Metoda MARGIN]]

Wczesny stop oparty na **marginesie lasu** (Barbareschi, Emmanuele, DSN-W 2025). Inaczej
niż pozostałe metody: **każda próbka dostaje tę samą liczbę drzew** `N* = T (mu + k sigma)`
— pierwszych `N*` drzew z rankingu ważności. Stąd dziedziczy po [[base#FixedVoting]],
nie po `SequentialPruning`.

`Ranking`: `"mean_d_m"` (domyślny, kryterium MeanD-M), `"accuracy"`, `"none"`.

Warianty własne mają ten sam ranking, a inną regułę `N*`: [[#MarginPi]] dobiera ją pod
poziom zgodności `pi` z pełnym lasem ([[#agreement_curve]], [[#n_trees_for_agreement]]),
[[#MarginWorstCase]] z pesymistycznego marginesu ([[#trees_needed]],
[[#n_trees_for_quantile]]). Wspólna część klas: [[#RankedVoting]].

## calibration_predictions
```python
def calibration_predictions(rf, X_train, y_train, n_calib=None, seed=0) -> (pred, y)
```
Zbiór kalibracyjny z OOB:
- `pred[i, n]` — indeks klasy drzewa `i` dla próbki `n`, **`-1`** gdy drzewo widziało
  próbkę,
- `y[n]` — indeks klasy prawdziwej.

Używa [[oob#sample_rows]] i [[oob#oob_predictions]]. Zostawia tylko próbki z ≥ 2
głosującymi drzewami (margines bez jednego drzewa musi być określony). Odpowiednik dla
`calib="val"`: [[validation#val_predictions]].

## votes_from_predictions
```python
def votes_from_predictions(pred, l) -> IntArray
```
`votes[n, c]` = liczba drzew głosujących na `c` (wartości `-1` pomijane).

## vote_margin
```python
def vote_margin(votes, y) -> FloatArray
```
`(głosy klasy prawdziwej − głosy najlepszej innej klasy) / liczba głosów`. Klasa
prawdziwa jest wyłączana z konkursu przez ustawienie jej na `-1` w kopii.

## margin_stats
```python
def margin_stats(votes, y) -> (mu, sigma)
```
Średnia i odchylenie standardowe marginesu **tylko próbek poprawnie sklasyfikowanych**
przez głosowanie. Brak takich próbek → `ValueError`.

## n_trees_from_margin
```python
def n_trees_from_margin(T, mu, sigma, k) -> int
```
`N* = ceil(T (mu + k sigma))` obcięte do `[1, T]`. Sufit — zachowawczo (artykuł nie podaje
zaokrąglenia).

## margin_drop
```python
def margin_drop(pred, y, l) -> FloatArray
```
Kryterium **MeanD-M**: średni spadek marginesu próbek po usunięciu danego drzewa.
Optymalizacja: skutek usunięcia drzewa zależy tylko od klasy, na którą głosowało, więc
`drops[n, c]` liczone jest raz dla pary (próbka, klasa), a wynik drzewa `i` to średnia
`drops[voting, p[voting]]` po próbkach, na które głosuje. Drzewo bez głosów → `-inf`.

## tree_accuracy
```python
def tree_accuracy(pred, y) -> FloatArray
```
Trafność każdego drzewa na próbkach, na które głosuje (`-inf`, gdy na żadną).

## rank_trees
```python
def rank_trees(pred, y, l, ranking="mean_d_m") -> IntArray
```
Indeksy drzew od najważniejszego: `none` → kolejność lasu, `mean_d_m` →
[[#margin_drop]], `accuracy` → [[#tree_accuracy]]. Sortowanie stabilne: remisy
rozstrzyga kolejność lasu.

## agreement_curve
```python
def agreement_curve(pred, order, l) -> FloatArray
```
`agree[n-1]` dla `n = 1..T`: odsetek próbek, dla których głosowanie `n` pierwszych drzew
`order` daje tę samą klasę co głosowanie wszystkich drzew (remis → niższy indeks klasy,
jak w [[base#FixedVoting]]). Głosy `-1` (OOB: drzewo widziało próbkę) są pomijane, a
próbka bez żadnego głosu wśród `n` drzew liczy się jako niezgodna. Jedna pętla po
drzewach z narastającymi głosami: `T` razy `argmax` po `(n_calib, l)`.

## n_trees_for_agreement
```python
def n_trees_for_agreement(agree, pi) -> int
```
Najmniejsze `n`, od którego `agree >= pi` dla **każdej** liczby drzew `n..T`. Krzywa nie
musi być monotoniczna, a samo „pierwsze `n` z `agree >= pi`” mogłoby trafić na przypadkowy
szczyt przed spadkiem poniżej `pi`. Po `T` drzewach zgodność to 1, więc wynik jest
w `[1, T]`.

## trees_needed
```python
def trees_needed(votes, T) -> IntArray
```
`n_x = ⌈T · (m − L + 1) / m⌉` w `[1, T]`, gdzie `m` to liczba głosów próbki, a `L` przewaga
lidera nad drugą klasą. Przy `m = T` (zbiór walidacyjny) `n_x = T − L + 1`: usunięcie
`L − 1` drzew zostawia liderowi ścisłą przewagę nawet wtedy, gdy wszystkie głosowały na
niego, więc decyzja przetrwa **dowolny** podzbiór `n_x` drzew. Remis → `T`. Sufit liczony
na liczbach całkowitych.

## n_trees_for_quantile
```python
def n_trees_for_quantile(need, pi) -> int
```
Najmniejsze `n` z `need ≤ n` dla co najmniej części `pi` próbek (element o indeksie
`⌈pi · len⌉ − 1` posortowanego `need`; poprawka `1e-9` na błąd zmiennoprzecinkowy).

## RankedVoting
Podklasa [[base#FixedVoting]], baza `MarginEarlyStop`, `MarginPi` i `MarginWorstCase`. Konstruktor:
`ranking`, `n_calib`, `name`, `calib`.
- `_calibrate(X_train, y_train, X_val, y_val) -> (pred, y)`: zbiór kalibracyjny
  ([[validation#val_predictions]] przy `calib="val"`, inaczej
  [[#calibration_predictions]]) i `ranking_order = rank_trees(...)`. Ranking jest liczony
  raz na las ([[memo#forest_memo]], klucz: `ranking`, `l` i [[memo#array_key]] zbioru
  kalibracyjnego), więc MARGIN, MARGINPI i MARGINWC jednego lasu na tych samych danych
  dzielą jedną tablicę (tylko do odczytu); warianty `_val` mają inny zbiór, więc osobny wpis.
- `_set_voters()`: `voters` = pierwsze `n_star` drzew rankingu.

## MarginEarlyStop
Nazwa: `MARGIN_k{k}` + przyrostek rankingu (`_acc`, `_norank`; domyślny `mean_d_m` nic nie
dodaje) + `_val`.

### MarginEarlyStop — konstruktor
```python
MarginEarlyStop(k=0.0, ranking="mean_d_m", n_calib=20000, name=None, calib="oob")
```

### MarginEarlyStop._fit
1. `super()._fit(data)`.
2. `RankedVoting._calibrate(data)`: dane kalibracyjne ([[validation#val_predictions]] przy
   `calib="val"`, z `data.labelled_val`; inaczej [[#calibration_predictions]], z
   `data.labelled_train`, [[base#FitData]]) i `ranking_order = rank_trees(...)` (indeksy drzew od
   najważniejszego; nazwa inna niż `order` metod z [[base#TreeOrder]], bo to tablica,
   a nie tryb kolejności).
3. `mu, sigma = margin_stats(...)`.
4. [[#set_k]].

### set_k
```python
def set_k(k) -> Self
```
Zmienia `k` bez ponownej kalibracji: liczy `n_star` ([[#n_trees_from_margin]])
i ustawia `voters` na pierwsze `n_star` drzew rankingu. Nazwa metody się nie zmienia.

Predykcja: [[base#FixedVoting]] na `voters`.

## MarginPi
Wariant własny (nie z artykułu). Nazwa: `MARGINPI_pi{pi}` + przyrostek rankingu + `_val`.
Osobny przedrostek, żeby [[tradeoff#method_family]] nie łączył go w jedną rodzinę z
`MARGIN_k…`. Ma atrybut `pi`, więc podsumowanie sprawdza `agree_full ≥ pi`.

```python
MarginPi(pi=0.98, ranking="mean_d_m", n_calib=20000, name=None, calib="oob")
```

`_fit`: `super()._fit(data)`, `RankedVoting._calibrate`, `agreement = agreement_curve(pred,
ranking_order, l)`, [[#set_pi]].

### set_pi
```python
def set_pi(pi) -> Self
```
Zmienia `pi` bez ponownej kalibracji: `n_star = n_trees_for_agreement(agreement, pi)`
i `voters` jak w `set_k`. Nazwa się nie zmienia.

## MarginWorstCase
Wariant własny (nie z artykułu). Nazwa: `MARGINWC_pi{pi}` albo `MARGINWC_k{k}_norm`
+ przyrostek rankingu + `_val` (przyrostek reguły z `NAME_SUFFIX["rule"]`, więc
[[tradeoff#method_family]] daje osobne rodziny `MARGINWC` i `MARGINWC_norm`).

```python
MarginWorstCase(rule="quantile", pi=None, k=None, ranking="mean_d_m", n_calib=20000,
                name=None, calib="oob")
```
- `rule="quantile"`: `pi` (domyślnie 0,98); `k` podane → `ValueError`. `_fit`:
  `need = sort(trees_needed(votes, T))`, `set_pi(pi)` → `n_trees_for_quantile`. Ma `pi`,
  więc podsumowanie sprawdza `agree_full ≥ pi`.
- `rule="normal"`: `k` (domyślnie 2,0); `pi` podane → `ValueError`, `self.pi = None`.
  `_fit`: `mu, sigma = margin_stats(...)` jak w MARGIN, `set_k(k)` →
  `n_trees_from_margin(T, 1 − mu, sigma, k)` = `⌈T(1 − μ + kσ)⌉` w `[1, T]`.

`set_pi` / `set_k` dla nie swojej reguły → `ValueError`.

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

Barbareschi, Emmanuele, *A Margin Based Early-Stopping Approach for Random Forest
Classifiers* (DSN-W 2025). Opis metody: [[Metoda MARGIN]].

### Metoda

Margines próbki `x` (rozdz. II-B artykułu):

```
M_x = (v_c - v_c*) / N
```

`v_c` to głosy klasy prawdziwej, `v_c*` głosy najczęściej wybieranej innej klasy, `N`
liczba głosujących drzew. `M_x > 0` oznacza poprawną klasyfikację.

Faza offline (rozdz. III-A), na zbiorze kalibracyjnym z etykietami:

1. ranking drzew od najbardziej do najmniej istotnego,
2. średnia `mu` i odchylenie standardowe `sigma` marginesu próbek poprawnie
   sklasyfikowanych, a z nich `N* = N * (mu + k * sigma)`. Większe `k` to więcej drzew,
   mniejsze to krótsza inferencja.

Faza po wdrożeniu (rozdz. III-B): każdą próbkę ocenia `N*` pierwszych drzew rankingu,
wynik to głosowanie większościowe tych drzew. Liczba drzew jest stała dla wszystkich
próbek, dlatego klasa dziedziczy po `FixedVoting`, a nie po `SequentialPruning`.

### Zbiór kalibracyjny — calibration_predictions

W artykule zbiór kalibracyjny to połowa zbioru testowego. Tutaj są to domyślnie próbki
uczące oceniane out-of-bag ([[oob#Szczegóły implementacji|oob: Szczegóły implementacji]]), więc cały zbiór testowy zostaje do pomiaru, tak
jak dla pozostałych metod. Skutek: margines jest dzielony przez liczbę drzew, które na
próbkę głosowały (ok. 37% lasu), a nie przez `N`.

`MarginEarlyStop(calib="val")` kalibruje się zamiast tego na zbiorze walidacyjnym
(`val_predictions`, [[oob#Szczegóły implementacji|oob: Szczegóły implementacji]]), bliżej artykułu: głosują wszystkie drzewa, `pred` nie ma
wartości `-1`, a margines jest dzielony przez `T`. Zbiór testowy też zostaje cały, bo
zbiór walidacyjny pochodzi z danych uczących ([[measure#ForestMethods — metody jednego lasu|measure: ForestMethods — metody jednego lasu]]). Nazwa: `MARGIN_k0_val`.

Funkcja zwraca `(pred, y)`:

- `pred[i, n]` to indeks klasy, na którą drzewo `i` głosuje dla próbki `n`, albo `-1`,
  jeśli drzewo widziało tę próbkę przy uczeniu (nie głosuje). Typ `int16`, bo macierz ma
  `T × n_calib` elementów.
- `y[n]` to indeks klasy prawdziwej.
- Zostają tylko próbki z co najmniej dwoma głosami: margines po usunięciu jednego drzewa
  musi być określony.
- `n_calib` ogranicza liczbę próbek (`None` = wszystkie).

### Ranking drzew

`rank_trees(pred, y, l, ranking)` zwraca indeksy drzew od najważniejszego. Remisy
rozstrzyga kolejność lasu (sortowanie stabilne).

- `"mean_d_m"`: malejąco według `margin_drop`. To kryterium MeanD-M (Yang i in.,
  2012) użyte w eksperymentach artykułu: o ile średnio spada margines próbek, gdy to
  jedno drzewo usuniemy z zespołu. Średnia jest po próbkach, na które drzewo głosuje;
  drzewo bez głosów dostaje `-inf`.
- `"accuracy"`: malejąco według trafności pojedynczego drzewa (`tree_accuracy`).
- `"none"`: kolejność lasu.

**Jak `margin_drop` unika pętli po parach (drzewo, próbka).** Skutek usunięcia
drzewa zależy tylko od klasy, na którą głosowało. Wystarczy więc policzyć
`drops[n, c]` = spadek marginesu próbki `n` po odjęciu jednego głosu od klasy `c`
(`l` przebiegów po próbkach), a potem dla każdego drzewa uśrednić `drops[n, pred[i, n]]`
po jego próbkach. Dla par, w których nikt nie głosował na `c`, wartość jest bez sensu,
ale nigdy nie jest czytana.

Ranking jest liczony raz, względem pełnego lasu. Wariant iteracyjny (ponowna ocena po
każdym usunięciu) nie jest zaimplementowany.

### Liczba drzew

- `margin_stats(votes, y)`: „poprawnie sklasyfikowana” znaczy, że `argmax` głosów
  (tak jak w `full_voting`) wskazuje klasę prawdziwą.
- `n_trees_from_margin(T, mu, sigma, k)`: artykuł nie podaje zaokrąglenia; kod zaokrągla
  w górę (zachowawczo: w razie wątpliwości jedno drzewo więcej) i ogranicza do `[1, T]`.
- `set_k(k)` zmienia `k` i `n_star` bez ponownej kalibracji (artykuł: strojenie `k` po
  wdrożeniu). Nazwa metody w wynikach zostaje taka, jak przy utworzeniu.

Po `fit`: `ranking_order` (indeksy drzew od najważniejszego), `mu`, `sigma`, `n_star`,
`voters` (pierwsze `n_star` drzew
rankingu).

### Wariant MarginPi

Wzór `N* = T (mu + k sigma)` nie ma wyprowadzenia w artykule i nie jest związany z żadnym
poziomem zgodności; `N*` rośnie wręcz ze średnim marginesem, czyli na łatwych zbiorach
daje prawie cały las. Dla metody ze stałym `N*` krzywa zgodność–koszt zależy tylko od
rankingu; wzór wybiera jedynie punkt na tej krzywej. `MarginPi` wybiera ten punkt wprost:
najmniejsze `N*`, od którego zgodność z pełnym lasem na zbiorze kalibracyjnym jest
`>= pi`.

**OOB.** Dla próbki uczącej spośród `n` pierwszych drzew rankingu głosują tylko jej drzewa
out-of-bag (ok. 37%), a „pełny las” to jej wszystkie drzewa OOB. Krzywa opisuje więc las
ok. 2,7 raza mniejszy przy tej samej proporcji `n / T`. Mniej głosów to mniej stabilne
głosowanie, więc oszacowanie jest zwykle zachowawcze (`N*` większe niż trzeba). Przy
`calib="val"` głosują wszystkie drzewa i krzywa jest zgodnością wprost.

**Gwarancja przybliżona.** `pi` jest spełnione na zbiorze kalibracyjnym (estymata
punktowa), nie z zapasem na błąd próby. Przy małym zbiorze walidacyjnym zgodność na teście
bywa nieco poniżej `pi` (sprawdzenie: 1400 próbek walidacyjnych, `pi = 0,98`, zgodność
0,974–0,983).

**Ranking.** Domyślnie ten sam co w MARGIN (`mean_d_m`), żeby wariant różnił się tylko
doborem `N*`. MeanD-M patrzy na etykiety, nie na zgodność z pełnym lasem; `ranking="none"`
celuje wprost w `agree_full`.

### Wariant MarginWorstCase

Próbka z przewagą `L` z `m` głosów zachowuje decyzję dla dowolnego podzbioru więcej niż
`m(1 − M)` drzew (`M = L / m`): w najgorszym razie wszystkie usunięte drzewa głosowały na
lidera. Przy stałym `N*` decydują próbki o małym marginesie, więc `N*` bierze się
z pesymistycznego marginesu.

- `"quantile"`: margines lider–druga klasa dla wszystkich próbek kalibracyjnych (cel to
  zgodność z pełnym lasem, nie trafność) i kwantyl rzędu `pi` potrzebnych liczb drzew.
  Przy `calib="val"` co najmniej `pi` próbek kalibracyjnych zachowuje decyzję dla
  **dowolnego** podzbioru `N*` drzew, więc i dla prefiksu rankingu; stąd `N*` MarginWC ≥
  `N*` MarginPi przy tym samym `pi` (test). Przy OOB ułamek `(m − L + 1) / m` jest
  przeskalowany na `T` i gwarancja jest przybliżona.
- `"normal"`: wzór `T(1 − (μ − kσ))` z `μ, σ` z `margin_stats` (margines klasy prawdziwej,
  tylko poprawne próbki), jak w notatce, z której pochodzi wariant. Zakłada w przybliżeniu
  normalny rozkład marginesu; marginesy są skośne (skupione przy 1), więc `k` nie ma
  związku z odsetkiem próbek.

**Wynik: gwarancja z najgorszego przypadku jest bardzo zachowawcza.** Próbki przy granicy
decyzyjnej mają `L` bliskie 0, więc `n_x ≈ T`. Wystarczy, że jest ich więcej niż `1 − pi`,
a `N*` wychodzi bliskie `T`. Prefiks rankingu zachowuje ich decyzję znacznie częściej niż
w najgorszym przypadku (MarginPi to mierzy), więc MarginWC nadaje się raczej na
zachowawczą granicę górną niż na szybką metodę.
