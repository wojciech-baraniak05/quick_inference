---
tags: [index, słownik]
aliases: [Oznaczenia, Glossary]
---

# Słownik oznaczeń i pojęć

## Oznaczenia

| Symbol | Znaczenie |
|---|---|
| `T` | liczba drzew lasu |
| `l` | liczba klas (w regresji `0`) |
| `pi` | poziom ufności: wymagane prawdopodobieństwo zgodności z pełnym lasem |
| `t = (t_1, …, t_l)` | głosy zebrane do tej pory; `t_1` lider, `t_2` druga klasa |
| `s` | liczba odpytanych dotąd drzew (`s = sum(t)`) |
| `threshold` | tablica progów: najmniejsza liczba głosów lidera pozwalająca przerwać |
| `n_used` | liczba drzew faktycznie odpytanych dla próbki |
| `delta` | tolerancja w regresji (jednostki celu); `delta_std` — w odch. std `y_train` |
| `pi_adj` | regresja: poziom użyty w mnożniku `c[t]`, skalibrowany tak, by błąd w chwili stopu był ≤ `1 - pi` ([[calibration#Kalibracja poziomu]]); `calibrate` = `"oob"` / `"normal"` / `"none"` |
| `alpha` | `1 - pi` (GLEE) |
| `lam` | waga a priori z danych w [[own#Own]] |
| `t_oob`, `sigmaoob_2` | wartość startowa rozrzutu wyjść drzew w [[own_regression#OwnRegression]]: próbka startuje z `t_oob` wyjściami o wariancji `sigmaoob_2` (mediana wariancji wyjść out-of-bag próbek uczących); dawniej `nu0`, `sigma0_2` |

## Typy

Zdefiniowane w [[base]].

| Alias | Znaczenie |
|---|---|
| `Features` | `float32`, kształt `(n, n_cech)` — format wejścia drzew sklearn |
| `IntArray` | głosy `(n, l)`, indeksy klas, liczby drzew, progi |
| `FloatArray`, `BoolArray` | `float64`, `bool` |
| `Labels` | etykiety w typie `rf.classes_` |
| `Prediction` | `(y_pred, n_used)` |
| `Order` | `"fixed"` / `"shuffled"` / `"random"` |
| `Multiclass` | `"full"` / `"pair"` / liczba `k >= 2` (`"pair"` = 2) |
| `Calib` | `"oob"` / `"val"` |
| `Task` | `"classification"` / `"regression"` |

## Pojęcia

- **Wczesny stop (early stopping / instance-based pruning)** — drzewa głosują po kolei,
  a próbka kończy, gdy reguła stopu uzna wynik za pewny. Implementacja pętli:
  [[base#SequentialPruning]].
- **Kolejność drzew (`order`)**
  - `fixed` — kolejność `rf.estimators_`,
  - `shuffled` — jedna losowa permutacja lasu dla wszystkich próbek (w `fit`),
  - `random` — każda próbka ma własną permutację (przy predykcji).
  Przyrostki nazw: `""`, `_shuf`, `_rand` (`TreeOrder.SUFFIXES`, [[base#SUFFIXES]]).
- **`multiclass = k`** — zamiast tablicy dla wszystkich `l` klas: tablica dla lidera
  i `k − 1` najsilniejszych rywali, pozostałe klasy pomijane. Działa przy dowolnej liczbie
  klas; przyrostek `_top{k}`. `k = 2` (dawniej `"pair"`) to „lider kontra druga klasa”.
- **`rivals`** (HYPER, OWN przy `multiclass = k`) — `"anonymous"`: a priori per klasa
  lidera, rywale bez tożsamości; `"identified"`: a priori dla każdego podzbioru `k` klas
  (przyrostek `_id`, liczy się długo).
- **Kalibracja (`calib`)** — skąd metoda bierze dane do oszacowań:
  - `oob` — głosy drzew, które nie widziały próbki uczącej ([[calib_data]]),
  - `val` — osobny zbiór walidacyjny, którego las nie widział ([[calib_data#Zbiór walidacyjny]]); wymaga
    `val_size > 0`. Przyrostek nazwy `_val`.
- **Out-of-bag (OOB)** — w bootstrapie każde drzewo nie widzi ok. 37% próbek uczących;
  ich predykcje są „uczciwe” jak na danych testowych.
- **Rodzina metod** — ta sama metoda dla kilku `pi` (albo `k`); jej krzywa koszt –
  zgodność pozwala porównać metody przy tej samej zgodności ([[tradeoff]]).
- **Metody odniesienia** — `rf_sklearn` (soft voting / `rf.predict`), `full_voting`
  (hard voting wszystkich drzew), `full_averaging` (regresja). Względem nich liczone są
  `agree_*` i `speedup_vs_*` ([[metrics]]).
- **Przebieg (run)** — jeden zbiór × jeden seed × jeden fold × jeden las × ustawienia.
  W pliku wyników wiersz to (przebieg, scenariusz, metoda) — [[storage]].
- **Przejście (pass)** — wszystkie foldy jednego seeda na jednym zbiorze; przy walidacji
  krzyżowej każda próbka jest w nim w teście dokładnie raz. Jednostka testów na poziomie
  próbek (McNemar, gwarancja `pi`) — [[stat_tests]].
- **Fold** — jedna z `folds` części walidacji krzyżowej; `fold = 0` także przy podziale
  train/test — [[Konfiguracja#Podział danych: seeds i folds]].
- **Scenariusz (`mode`)** — `batch` (cały `X_test` naraz) albo `online` (próbka po próbce,
  pierwsze `n_online` próbek) — [[modes#Scenariusze]].
- **`train_set`** — na czym uczono las: `train` (cała część ucząca) albo `train_no_val`
  (bez zbioru walidacyjnego) — [[run#Wybór lasów]].
