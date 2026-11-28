---
tags: [moduł, methods, metoda]
źródło: src/methods/margin.py
aliases: [margin.py]
---

# margin — `src/methods/margin.py`

> Opis metody: [[Metoda MARGIN]]

Wczesny stop oparty na **marginesie lasu** (Barbareschi, Emmanuele, DSN-W 2025). Inaczej
niż pozostałe metody: **każda próbka dostaje tę samą liczbę drzew** `N* = T (mu + k sigma)`
— pierwszych `N*` drzew z rankingu ważności. Stąd dziedziczy po [[base#FixedVoting]],
nie po `SequentialPruning`.

`Ranking`: `"mean_d_m"` (domyślny, kryterium MeanD-M), `"accuracy"`, `"none"`.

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

## MarginEarlyStop
Nazwa: `MARGIN_k{k}` + `_val`.

### MarginEarlyStop — konstruktor
```python
MarginEarlyStop(k=0.0, ranking="mean_d_m", n_calib=20000, name=None, calib="oob")
```

### MarginEarlyStop.fit
1. `super().fit(rf)`.
2. Dane kalibracyjne: [[validation#val_predictions]] (`calib="val"`, wymaga `X_val`,
   `y_val`) albo [[#calibration_predictions]] (wymaga `X_train`, `y_train`).
3. `ranking_order = rank_trees(...)` (indeksy drzew od najważniejszego; nazwa inna niż
   `order` metod z [[base#TreeOrder]], bo to tablica, a nie tryb kolejności),
   `mu, sigma = margin_stats(...)`.
4. [[#set_k]].

### set_k
```python
def set_k(k) -> Self
```
Zmienia `k` bez ponownej kalibracji: liczy `n_star` ([[#n_trees_from_margin]])
i ustawia `voters` na pierwsze `n_star` drzew rankingu. Nazwa metody się nie zmienia.

Predykcja: [[base#FixedVoting]] na `voters`.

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
zbiór walidacyjny pochodzi z danych uczących ([[forest_methods#ForestMethods — metody jednego lasu|forest_methods: ForestMethods — metody jednego lasu]]). Nazwa: `MARGIN_k0_val`.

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

Po `fit`: `order` (ranking), `mu`, `sigma`, `n_star`, `voters` (pierwsze `n_star` drzew
rankingu).
