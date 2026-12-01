---
tags: [metoda, klasyfikacja]
aliases: [HYPER, HYPER_pi98]
źródło: "Soto, Suárez, Martínez-Muñoz, An urn model for majority voting in classification ensembles, NIPS 2016"
---

# HYPER (IB pruning z a priori z danych)

## W skrócie

Ta sama reguła co w [[Metoda IB pruning|IB pruning]] — stop, gdy P(lider wygra pełne
głosowanie) ≥ `pi` — ale zamiast płaskiego a priori HYPER **szacuje z danych**, jak
zwykle rozkładają się głosy lasu. Jeśli las na większości próbek jest prawie jednomyślny,
HYPER „wie” o tym i przerywa wcześniej niż IB. Tablica progów zależy od danych, więc
jest liczona w `fit` dla każdego lasu.

## Jak działa

**Intuicja.** Las dla jednej próbki to **urna** z `T` kulami (drzewa) w `l` kolorach
(klasy). Skład urny `T = (T_1, …, T_l)` — ile drzew głosuje na którą klasę — jest
nieznany; odpytywanie drzew to losowanie kul **bez zwracania** (rozkład
hipergeometryczny). Po głosach `t` pytamy: jakie składy urny są możliwe i w ilu z nich
wygrywa obecny lider? Odpowiedź zależy od tego, jakie składy są *a priori* typowe — i to
HYPER bierze z danych.

**Krok po kroku (`fit`).**
1. **Głosy kalibracyjne.** Z `calib = "oob"` (domyślnie): dla `n_prior` losowych próbek
   uczących głosują tylko drzewa, które ich nie widziały (out-of-bag, ok. 37% lasu).
   Z `calib = "val"`: wszystkie drzewa na zbiorze walidacyjnym ([[Opcje wspólne#calib]]).
2. **Skalowanie do `T`.** Głosy próbki są przeskalowane do `T` drzew
   (`T_i ≈ T · głosy_i / suma`, zaokrąglenie metodą największych reszt, żeby suma była
   dokładnie `T`).
3. **A priori.** Histogram składów urny, wygładzony oknem `smooth` (domyślnie 5)
   i znormalizowany.
4. **Tablica progów.** Rekurencja wstecz po liczbie odpytanych drzew daje dla każdego
   układu głosów `P*(t, T)`; próg = najmniejsza liczba głosów lidera, od której
   `P* ≥ pi`. A priori nie jest symetryczne, więc **każda klasa prowadząca ma własną
   tablicę**: `threshold[c, głosy pozostałych klas]`.

**Predykcja.** Jak w IB: drzewo po drzewie, stop, gdy głosy lidera `c` ≥
`threshold[c, rest]`.

**Wzory.**

```
P(T | t)  ∝  C(T_1, t_1) · … · C(T_l, t_l) · P(T)
P*(t, T)  =  Σ P(T | t) po składach T, w których wygrywa lider z t
stop, gdy P*(t, T) ≥ pi
```

Przy jednostajnym `P(T)` to dokładnie IB pruning (Stwierdzenie 3 artykułu); w kodzie
tablice są wtedy identyczne.

## Parametry

| Parametr        | Domyślnie         | Co zmienia                                                                                                                           | Więcej drzew, gdy…                                                        | Przyrostek nazwy | Źródło                                                    |
| --------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------- | ---------------- | --------------------------------------------------------- |
| `pi`            | `0.99`            | wymagane P(zgodność) w chwili stopu, **średnio po a priori**                                                                         | `pi` rośnie                                                               | `_pi98`          | artykuł                                                   |
| `n_prior`       | `20000`           | ile próbek uczących (walidacyjnych) użyć do a priori; `None` = wszystkie                                                             | — (więcej próbek = dokładniejsze a priori, dłuższy `fit`)                 | —                | kod                                                       |
| `smooth`        | `5`               | szerokość okna wygładzania a priori; `0` lub `1` = bez                                                                               | — (większe okno = gładsze a priori, mniej wrażliwe na szum małego zbioru) | —                | artykuł (okno 5)                                          |
| `smooth_mode`   | `"mean"`          | `"mean"`: jak w kodzie autorów, przy brzegu gubi część masy składów jednomyślnych; `"mass"`: zachowuje całą masę                     | `"mean"` (zaniża udział jednomyślnych próbek)                             | `_mass`          | **sugestia własna** (`mass`)                              |
| `prior_balance` | `"none"`          | `"balanced"`: każda klasa prowadząca ma w a priori tę samą masę, więc `pi` jest średnią po klasach, nie po próbkach                  | `"balanced"` na danych niezbalansowanych                                  | `_bal`           | **sugestia własna**                                       |
| `multiclass`    | `"full"`          | `k` (`"pair"` = 2): a priori i tablice dla lidera i `k − 1` najsilniejszych rywali; dowolna liczba klas, `k <= 3` przy 501 drzewach  | —                                                                         | `_top{k}`        | dokument projektu, [[Opcje wspólne#multiclass]]           |
| `rivals`        | `"anonymous"`     | `"identified"`: osobne a priori dla każdego podzbioru `k` klas zamiast anonimowych rywali; **liczy się długo** (do `C(l, k)` tablic) | —                                                                         | `_id`            | założenie projektu, [[Opcje wspólne#rivals (HYPER, OWN)]] |
| `calib`         | `"oob"`           | `"val"`: a priori z głosów na zbiorze walidacyjnym (wymaga `val_size > 0`)                                                           | —                                                                         | `_val`           | dokument projektu, [[Opcje wspólne#calib]]                |
| `order`, `seed` | `"fixed"`, `None` | kolejność drzew                                                                                                                      | —                                                                         | `_shuf`, `_rand` | [[Opcje wspólne#order]]                                   |
| `name`          | auto              | własna nazwa                                                                                                                         | —                                                                         | —                | kod                                                       |

```toml
[[methods]]
type = "hyper"
pi = 0.98
# smooth_mode = "mass"        # HYPER_pi98_mass
# prior_balance = "balanced"  # HYPER_pi98_bal: chroni klasę rzadką
# calib = "val"               # HYPER_pi98_val (potrzebne benchmark.val_size > 0)
```

## Różnice względem oryginału

| Artykuł                                                              | Tutaj                                                                                                                                                                              | Rodzaj              | Wpływ na wyniki                                                                                           |
| -------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- | --------------------------------------------------------------------------------------------------------- |
| `P*` liczone sumą wzoru (3) po wszystkich składach dla każdego stanu | rekurencja wstecz po warstwach w NumPy (`f(t) = Σ_i (t_i+1)/(s+1) · f(t + e_i)`), zwykłe prawdopodobieństwa zamiast silni                                                          | implementacja       | te same progi; `T = 501`: 0,03 s (2 klasy), ok. 5 s (3 klasy); brak problemów numerycznych przy dużym `T` |
| wygładzanie oknem 5                                                  | okno obcinane do składów możliwych (jak `smooth_matrix` w kodzie autorów), bez dopełniania zerami                                                                                  | uzupełnienie luki   | dopełnianie zerami zaniżało składy jednomyślne (0,50 → 0,375)                                             |
| zaokrąglenie przeskalowanych głosów nieopisane                       | metoda największych reszt (suma dokładnie `T`)                                                                                                                                     | uzupełnienie luki   | —                                                                                                         |
| stop przy `P* > pi`                                                  | `P* ≥ pi`, jak w IB                                                                                                                                                                | drobna zmiana       | pomijalny                                                                                                 |
| remis w pełnym zespole                                               | przegrana lidera (jak w IB, kodzie autorów i dokumencie projektu)                                                                                                                  | uzupełnienie        | przy jednostajnym a priori HYPER = IB dla każdego `T`                                                     |
| `P*` traktowane jak monotoniczne                                     | próg za **ostatnim** stanem z `P* < pi` (wygładzone a priori nie musi dawać monotoniczności); stany niemożliwe według a priori nie przerywają, chyba że wynik jest już przesądzony | zabezpieczenie      | każdy stop spełnia `P* ≥ pi`                                                                              |
| brak limitu rozmiaru                                                 | a priori ma `(T+1)^(l−1)` komórek, limit 2 mln (`MAX_CELLS`); przy 501 drzewach 2–3 klasy, więcej → metoda pominięta                                                               | ograniczenie        | dla 4+ klas użyj `multiclass = 2` albo `3`                                                                |
| —                                                                    | `smooth_mode = "mass"`                                                                                                                                                             | **sugestia własna** | udział jednomyślnych próbek w a priori jak w danych (0,50 zamiast 0,44 w teście)                          |
| —                                                                    | `prior_balance = "balanced"`                                                                                                                                                       | **sugestia własna** | znika strata klasy rzadkiej, ale rośnie ogólna niezgodność                                                |
| tylko pełna reguła                                                   | `multiclass = k` z a priori `k` klas na klasę prowadzącą (`rivals`)                                                                                                                | założenie projektu  | przybliżenie, `agree_full` trzeba sprawdzać                                                               |
| a priori z danych uczących                                           | dodatkowo `calib = "val"`                                                                                                                                                          | rozszerzenie        | wymaga odłożenia danych z treningu lasu                                                                   |

## Czego się spodziewać

- **`agree_full` blisko `pi`, a nie dużo powyżej** (jak w IB); w pojedynczych przebiegach
  może spaść nieco poniżej, bo a priori jest tylko oszacowaniem. W zamian mniej drzew.
  Próbny przebieg (5000 próbek, 2 klasy, 501 drzew, `pi = 0.98`, 2 seedy): HYPER 14,5
  drzewa przy `agree_full` 0,981, IB 19,0 przy 0,996 — to jeden mały zbiór, nie wynik badania.
- **Klasa rzadka.** `pi` to zgodność średnia po próbkach. Na danych niezbalansowanych
  a priori to prawie same jednomyślne składy klasy częstej, więc HYPER staje po 1 drzewie
  i gubi 36–60% predykcji klasy rzadkiej pełnego lasu (`imbalanced`, `multi_rare_class`,
  `rare_event`), choć `agree_full` ≈ 0,999. Widać to w `agree_full_minclass`.
  `prior_balance = "balanced"` usuwa tę stratę, ale w HYPER ogólna niezgodność rośnie
  (`hard_nonlinear` 1,9% → 2,6%, czyli ponad `1 − pi`); w [[Metoda własna OWN|OWN]] tego
  kosztu nie ma.
- Wymaga lasu z `bootstrap=True` (dla `calib = "oob"`) i `X_train`.
- `Hyper.expected_trees()` szacuje średnią liczbę drzew z samego a priori (Monte Carlo),
  bez danych testowych.

## W kodzie

- [[hyper]] — `prior_from_votes`, `smooth_valid`, `leader_weights`, `hyper_table`,
  `topk_prior`, `topk_table`, `subset_priors`, `subset_tables`, `Hyper`
- [[oob]], [[validation]] — głosy kalibracyjne
- [[own]] — podklasa `Own`
