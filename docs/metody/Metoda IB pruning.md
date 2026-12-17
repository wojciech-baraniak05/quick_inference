---
tags: [metoda, klasyfikacja]
aliases: [IB pruning, ib_pruning, IB_pi98]
źródło: "Hernández-Lobato, Martínez-Muñoz, Suárez, Statistical instance-based pruning in ensembles of independent classifiers, IEEE TPAMI 31(2), 2009"
---

# IB pruning (statystyczny instance-based pruning)

## W skrócie

Drzewa są pytane po kolei. Po każdym głosie metoda sprawdza, czy klasa prowadząca
**wygra także po zebraniu wszystkich `T` głosów** z prawdopodobieństwem ≥ `pi`. Jeśli tak —
koniec. Decyzja zależy tylko od liczby głosów, więc jest policzona z góry jako tablica
progów i w czasie predykcji kosztuje jeden odczyt z tablicy. Nie używa żadnych danych.

## Jak działa

**Intuicja.** Drzewa lasu są uczone niezależnie, więc kolejność ich głosów jest
przypadkowa. Po kilku głosach `t = (t_1, …, t_l)` nie wiadomo, jak zagłosuje reszta, ale
im więcej głosów ma klasa, tym bardziej prawdopodobne, że dostanie kolejny. Artykuł
modeluje to **urną Polyi** (rozkład Dirichleta-wielomianowy z płaskim a priori): następny
głos trafia do klasy `i` z prawdopodobieństwem

```
(t_i + 1) / (t_1 + … + t_l + l)
```

**Krok po kroku.**
1. Offline (raz dla `T`, `l`, `pi`): rekurencja liczy dla każdego układu głosów
   prawdopodobieństwo, że lider ściśle wygra pełne głosowanie, i zapisuje **próg** —
   najmniejszą liczbę głosów lidera, od której to prawdopodobieństwo ≥ `pi`.
   Wynik: plik `src/quick_inference/tables/T{T}_L{l}_pi{pi·100}.npz`.
2. `fit`: wczytanie tablicy pasującej do lasu (`T` drzew, `l` klas).
3. Predykcja: drzewo po drzewie; po każdym głosie sortujemy głosy malejąco i przerywamy,
   gdy `t_1 ≥ threshold[t_2, …, t_l]`.

**Wzory.**

```
win_probability(t) = [t_1 > max(reszta)]                           gdy sum(t) == T
win_probability(t) = Σ_i P(głos do i) · win_probability(t + e_i)   w przeciwnym razie

threshold[t_2, …, t_l] = najmniejsze t_1, przy którym P(wygrana) ≥ pi
                         (T + 1, gdy przy tych t_2..t_l nie da się przerwać)
```

Tablica ma `l − 1` wymiarów zamiast `l`, bo wynik nie zależy od tego, *która* klasa
prowadzi (symetria), a przy ustalonych głosach rywali prawdopodobieństwo rośnie z `t_1`
(monotoniczność). Rywale są posortowani, więc `i`-ta klasa ma najwyżej `T / i` głosów
(ograniczenie z artykułu): tablica ma kształt `(T//2+1, …, T//l+1)` zamiast `(T+1)^(l−1)`,
np. 16 mln zamiast 11 mld komórek dla `T = 101`, `l = 6`.

**Przykład** (`T501_L2_pi98.npz`, 501 drzew, 2 klasy, `pi = 0.98`):
`threshold[:6] = [5, 7, 9, 11, 13, 14]`. Pięć jednogłośnych drzew wystarcza; przy jednym
głosie przeciw trzeba 7 za itd.

## Parametry

| Parametr | Domyślnie | Co zmienia | Więcej drzew, gdy… | Przyrostek nazwy | Źródło |
|---|---|---|---|---|---|
| `pi` | — (trzeba podać `pi` albo `table`) | wymagane P(zgodność z pełnym lasem) w chwili stopu; wybiera plik tablicy | `pi` rośnie | `_pi98` | artykuł |
| `table` | `None` | konkretny plik tablicy zamiast doboru po `T`, `l`, `pi` | — | — | kod |
| `multiclass` | `"full"` | `k` (`"pair"` = 2): reguła tylko dla lidera i `k − 1` najsilniejszych rywali na tablicy `T{T}_L{k}`; działa dla dowolnej liczby klas, ale przy `k < l` jest przybliżeniem | — (mniejsze `k` zwykle mniej) | `_top{k}` | dokument projektu, [[Opcje wspólne#multiclass]] |
| `order` | `"fixed"` | kolejność odpytywania drzew (`fixed` / `shuffled` / `random`) | — | `_shuf`, `_rand` | [[Opcje wspólne#order]] |
| `seed` | `None` | ziarno dla `shuffled` / `random` | — | — | kod |
| `name` | auto | własna nazwa w wynikach | — | — | kod |

`threshold` (gotowa tablica) można podać tylko z kodu, nie z configu.

```toml
[[methods]]
type = "ib_pruning"
pi = 0.98                  # → src/quick_inference/tables/T501_L2_pi98.npz dla lasu 501 drzew, 2 klasy
# multiclass = 2           # zbiory z 5+ klasami (albo 3 / 4: tablice T501_L3, T501_L4)
```

Brak tablicy dla danego `T` i `l` → metoda jest pomijana dla tego zbioru z ostrzeżeniem.
Nową tablicę generuje `generate_table(T, l, pi)` ([[ib_pruning#generate_table]],
[[Formaty danych#Tablice progów]]).

## Różnice względem oryginału

| Artykuł | Tutaj | Rodzaj | Wpływ na wyniki |
|---|---|---|---|
| reguła stopu wyliczana z modelu urny | ta sama reguła, zapisana jako tablica progów `l − 1` wymiarów i czytana raz na głos | implementacja | brak (te same decyzje) |
| klasyfikatory pytane w losowej kolejności | domyślnie kolejność `rf.estimators_` — drzewa lasu losowego są i tak wymienialne; `order = "random"` daje losową kolejność dla każdej próbki | zmiana domyślna | `fixed` jest dużo szybszy w batchu; zgodność podobna |
| remis | remis po wszystkich `T` głosach liczy się jako **przegrana** lidera (ostrożnie: przy remisie nie przerywamy) | uzupełnienie | ważne tylko przy parzystym `T`; używaj nieparzystego |
| tylko pełna reguła dla `l` klas | `multiclass = k`: tablica `k`-klasowa dla lidera i `k − 1` najsilniejszych rywali (`k = 2`: para lider – druga klasa) | rozszerzenie z dokumentu projektu | działa dla 4+ klas, ale `agree_full` może spaść poniżej `pi` |

## Czego się spodziewać

- **`agree_full` zwykle wyraźnie powyżej `pi`** (np. 0,997 przy `pi = 0.98`): `pi` to
  minimalne prawdopodobieństwo zgodności w chwili stopu, a większość próbek jest daleko od
  granicy decyzyjnej i staje z dużym zapasem.
- Na zbiorze `binary_check` mediana liczby drzew to **5**, średnia ok. 23 (ok. 4,7% lasu).
- **Limit klas.** Rekurencja ma rzędu `C(T + l, l)` stanów: przy `T = 501` tablica dla
  3 klas liczy się ok. 1,5 min, a dla 4 `generate_table` jest niewykonalne, ale gotowe
  tablice `T501_L4` są w repozytorium. Dla 5+ klas użyj `multiclass = 2` / `3` / `4` albo
  mniejszego `T` ([[Ograniczenia]]).
- Przyspieszenie zależy od trybu: online prawie proporcjonalne do `trees_frac`, batch dużo
  mniejsze ([[Badania#Batch a online]]).

## W kodzie

- [[ib_pruning]] — `win_probability`, `p_same`, `sorted_states`, `generate_table`, `IBPruning`
- [[base#SequentialPruning]] — wspólna pętla wczesnego stopu
- Tablice w repozytorium: [[Formaty danych]] (`T501_L2`, `T501_L3`, `T501_L4` i kilka mniejszych)
