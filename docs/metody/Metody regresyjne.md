---
tags: [metoda, regresja]
aliases: [Regresja, ib_reg, glee_reg, own_reg, IBREG, GLEEREG, OWNREG]
źródło: "dokument projektu (Projekt zespołowy: laboratorium 2), algorytmy 2 i 5, wzory (2), (6), (10)–(11)"
---

# Metody regresyjne: `ib_reg`, `glee_reg`, `own_reg`

## W skrócie

Las to `RandomForestRegressor`, a jego predykcją jest **średnia** wyjść drzew. Drzewa są
pytane po kolei; głosowanie kończy się, gdy z ufnością `pi` średnia wszystkich `T` drzew
leży nie dalej niż tolerancja `delta` od bieżącej średniej. Trzy metody różnią się tylko
tym, jak szeroki jest przedział: t-Studenta (`ib_reg`), normalny z poprawką na populację
skończoną (`glee_reg`) albo ten sam normalny, ale z rozrzutem startującym od wariancji
wyjść policzonej na danych uczących (`own_reg`).
Odniesieniem jest `full_averaging`.

> **`ib_reg` jest wycofana** (2026-12-05): po kalibracji praktycznie nie różni się od
> `glee_reg`. Kod jest w [[archive]] (nie ma jej w rejestrze ani w configach). Powody:
> [[Decyzje projektowe#Metody wycofane]].

## Jak działa

**Intuicja.** Po `t` drzewach znamy średnią `y_t` i rozrzut `s_t` ich wyjść. Jeśli rozrzut
jest mały, a odpytanych drzew dużo, średnia reszty nie odjedzie daleko — można przerwać.

**Warunek stopu** (wspólny):

```
c[t] · σ_t ≤ delta
```

| Metoda     | mnożnik `c[t]`                                   | rozrzut `σ_t`                                            | Skąd                                                                               |
| ---------- | ------------------------------------------------ | -------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `ib_reg` (archiwum) | `t_{t−1,(1+pi)/2} · sqrt((T − t) / (T · t))`     | `s_t`                                                    | przedział predykcyjny t-Studenta dla średniej pozostałych `T − t` wyjść (wzór (2)) |
| `glee_reg` | `z_{(1+pi)/2} · ρ_t / sqrt(t)`                   | `s_t`                                                    | przedział normalny z poprawką na populację skończoną `ρ_t` (wzór (6))              |
| `own_reg`  | jak `glee_reg`                                   | `sqrt((t_oob · sigmaoob² + (t − 1) · s_t²) / (t_oob + t − 1))` | metoda własna (zmiana wzorów (10)–(11), [[Decyzje projektowe#own_reg: GLEE z wartością startową z OOB zamiast a priori odwrotnego chi-kwadrat\|decyzja]]) |

**`own_reg`** to `glee_reg`, w którym liczenie rozrzutu zaczyna się już w treningu. Dla
każdej z `n_prior` próbek uczących liczy wariancję wyjść drzew, które jej nie widziały
(out-of-bag); `sigmaoob²` to mediana tych wariancji. W inferencji próbka startuje tak,
jakby miała już `t_oob` wyjść o wariancji `sigmaoob²`, i dokłada do nich wyjścia swoich
drzew. Przy małym `t` dominuje wiedza z danych uczących, potem rozrzut tej próbki.
`t_oob = 0` to dokładnie `glee_reg` z tym samym `t_min`. Rozrzut
nie spada do zera, więc dwa przypadkowo równe wyjścia nie zatrzymują próbki.

**Kalibracja poziomu `pi_adj`.** Przedział z poziomem `pi` jest poprawny dla *ustalonego*
`t`, ale warunek sprawdzamy po każdym drzewie, a próbka staje przy pierwszym `t`, w którym
`s_t` jest przypadkiem małe. W chwili stopu rozrzut jest więc niedoszacowany i błąd
przekracza `1 − pi` (dla `ib_reg`, `pi = 0.98`, `t_min = 2`: 4,1% zamiast 2% nawet przy
dokładnie normalnych wyjściach). Dlatego `fit` dobiera symulacją poziom `pi_adj ≥ pi`,
przy którym błąd w chwili stopu ≤ `1 − pi`, i to z nim liczy `c[t]`:
- `ib_reg`, `glee_reg`: najgorszy przypadek po skali wyjść (gwarancja dla próbki
  o dowolnym rozrzucie),
- `own_reg`: średni błąd po próbkach uczących (najgorszy przypadek przekreślałby wartość
  startową).

**Krok po kroku.**
1. `fit`: `delta` (z `delta_std` przeliczane na jednostki celu), ewentualnie `sigmaoob²`
   z danych OOB, kalibracja `pi_adj`, tablica progów sumy kwadratów
   `threshold_S[t]`.
2. Predykcja: drzewo po drzewie, aktualizacja średniej i sumy kwadratów (Welford), stop,
   gdy `S_t ≤ threshold_S[t]` — bez pierwiastka i dzielenia w pętli.

## Parametry

| Parametr        | Domyślnie                                                                    | Co zmienia                                                                                                                                                                                | Więcej drzew, gdy…                                                                                   | Przyrostek nazwy  | Metody                                             |
| --------------- | ---------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | ----------------- | -------------------------------------------------- |
| `pi`            | `0.99`                                                                       | ufność, że pełna średnia jest w tolerancji                                                                                                                                                | `pi` rośnie                                                                                          | `_pi98`           | wszystkie                                          |
| `delta`         | —                                                                            | tolerancja w jednostkach zmiennej celu (jak w dokumencie)                                                                                                                                 | `delta` maleje                                                                                       | `_d5`             | wszystkie (dokładnie jedno z `delta`, `delta_std`) |
| `delta_std`     | —                                                                            | tolerancja w odchyleniach standardowych `y_train`; jeden blok configu ma sens na zbiorach o różnej skali                                                                                  | `delta_std` maleje                                                                                   | `_ds0.05`         | wszystkie, **sugestia własna**                     |
| `t_min`         | `ib_reg`: 10, `glee_reg`: 15 / 30 / 45 (jak `min_votes` GLEE), `own_reg`: 15 | najmniej drzew przed stopem                                                                                                                                                               | rośnie                                                                                               | —                 | wszystkie                                          |
| `calibrate`     | `"oob"`                                                                      | skąd ścieżki do kalibracji `pi_adj`: `"oob"` — wyjścia OOB próbek uczących (prawdziwa skośność i ogony); `"normal"` — symulacja `N(0, 1)`, bez danych; `"none"` / `false` — `pi_adj = pi` | `"oob"` / `"normal"` (zwykle)                                                                        | `_ncal`, `_nocal` | wszystkie                                          |
| `n_calib`       | `5000`                                                                       | ile próbek uczących do kalibracji `"oob"`                                                                                                                                                 | —                                                                                                    | —                 | wszystkie                                          |
| `fpc`           | `true`                                                                       | poprawka na populację skończoną                                                                                                                                                           | `false`                                                                                              | —                 | `glee_reg`, `own_reg`                              |
| `t_oob`         | `5`                                                                          | waga wartości startowej rozrzutu w wyjściach drzew: próbka startuje z `t_oob` wyjściami o wariancji `sigmaoob²` (mediana wariancji OOB); `0` = `glee_reg` z tym samym `t_min`             | zależy od próbki: próbki o rozrzucie większym niż `sigmaoob²` stają wcześniej, o mniejszym — później | `_toob5`          | `own_reg`                                          |
| `n_prior`       | `20000`                                                                      | ile próbek uczących do mediany `sigmaoob²` (tylko dokładność, koszt w `fit`)                                                                                                              | —                                                                                                    | —                 | `own_reg`                                          |
| `order`, `seed` | `"fixed"`, `None`                                                            | kolejność drzew                                                                                                                                                                           | —                                                                                                    | `_shuf`, `_rand`  | wszystkie, [[Opcje wspólne#order]]                 |
| `name`          | auto                                                                         | własna nazwa                                                                                                                                                                              | —                                                                                                    | —                 | wszystkie                                          |

```toml
[benchmark]
task = "regression"
datasets = ["generated/regression"]
out_file = "results/regression.parquet"

[[methods]]
type = "full_averaging"

[[methods]]
type = "glee_reg"          # albo "own_reg"
pi = 0.98
delta_std = 0.05           # albo delta = ... w jednostkach celu
```

## Różnice względem dokumentu projektu

Artykuły źródłowe (IB, GLEE) dotyczą klasyfikacji; warianty regresyjne opisuje dokument
projektu. Poniżej to, co kod robi inaczej albo dopowiada.

| Dokument projektu | Tutaj | Rodzaj | Wpływ na wyniki |
|---|---|---|---|
| przedział z poziomem `pi`, sprawdzany po każdym drzewie | poziom `pi_adj ≥ pi` dobrany symulacją błędu w chwili stopu | **poprawka** (wielokrotne testowanie) | bez niej `agree_full` średnio 0,970 przy `pi = 0.98` |
| `t_min ≥ 2` | domyślnie `ib_reg`: 10, `glee_reg`: 15 / 30 / 45, `own_reg`: 15 | decyzja kodu | głębokie drzewa: 2–4% par drzew daje identyczne wyjście, `S_2 = 0` zatrzymywało próbkę po 2 drzewach (75–80% z błędem > `delta`); `glee_reg` z `t_min = 2`: `agree_full` 0,80–0,94 |
| tolerancja `delta` w jednostkach celu | dodatkowo `delta_std` | **sugestia własna** | przeliczona wartość w kolumnie `delta` wyników |
| a priori wariancji (`nu0`, `sigma0²`), kwantyl t-Studenta, `nu0` strojone na zbiorze walidacyjnym | wartość startowa `t_oob · sigmaoob²` (mediana wariancji OOB), stałe `t_oob` z configu, kwantyl normalny GLEE | zmiana | wcześniejsza wersja z empirycznym Bayesem dawała praktycznie to samo co stałe `nu0 = 5` ([[regression#Przed poprawką]]) |
| warunek `c[t] · s_t ≤ delta` | przekształcony do progu sumy kwadratów `S_t ≤ threshold_S[t]` | implementacja | brak (te same decyzje), szybsza pętla |
| — | `own_reg` nie ma `calib = "val"`: `sigmaoob²` zawsze z OOB | ograniczenie | — |
| HYPER i MARGIN | bez wariantów regresyjnych (dokument uzasadnia dlaczego) | zakres | — |

## Czego się spodziewać

- `pi` **nie jest gwarancją**: model zakłada w przybliżeniu normalne i niezależne wyjścia
  drzew. `agree_full` (odsetek próbek z `|y − y_full| ≤ delta`) trzeba mierzyć.
- Po poprawce kalibracji (8 zbiorów `generated/regression`, seedy 1–2, `pi = 0.98`,
  `delta_std = 0.05`): odsetek naruszeń średnio 1,25% (`ib_reg`), 1,26% (`glee_reg`),
  2,02% (`own_reg` w wersji sprzed 2026-12-14, gwarancja tylko średnia) przy ok. 126–144
  drzewach z 501. Szczegóły:
  [[regression#Wynik kalibracji na danych]].
- Typowe `pi_adj` (`T = 501`, `pi = 0.98`, `"normal"`): `ib_reg` ≈ 0,984 (`t_min = 10`),
  `glee_reg` ≈ 0,9895. Kalibracja kosztuje ok. 2,5 s na `fit`.
- `pi_adj = 1` (pełny las) oznacza, że reguła nie da się skalibrować — `fit` ostrzega
  (`RuntimeWarning`).
- `pi = 1` daje metodę, która nigdy nie przerywa.

## W kodzie

- [[regression]] — `SequentialRegression`, `student_multiplier`, `normal_multiplier`,
  `sum_sq_threshold`, `GleeRegression`, `FullAveraging`
- [[archive]] — `IBRegression` (wycofana)
- [[calibration]] — `oob_paths`, `calib_paths`, `stop_error_rate`, `calibrated_level`
- [[own_regression]] — `OwnRegression`, `own_level`
- [[calib_data#oob_variance_stats]] — wariancje wyjść OOB
