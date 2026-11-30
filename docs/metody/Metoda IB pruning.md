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
   Wynik: plik `data/tablice/T{T}_L{l}_pi{pi·100}.npz`.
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
(monotoniczność).

**Tylko możliwe stany: `t_i ≤ T/i`.** Głosy posortowane malejąco o sumie `≤ T` spełniają
`i · t_i ≤ T`, więc tablica ma kształt `(T//2 + 1, T//3 + 1, …, T//l + 1)` zamiast
`(T + 1)^(l − 1)`, a `generate_table` przechodzi tylko po krotkach rywali, dla których
istnieje taki stan (`2·t_2 + t_3 + … + t_l ≤ T`). Dla 3 klas i 501 drzew to 251 × 168
komórek zamiast 502 × 502. Rekurencja i progi są te same (przeliczone tablice są identyczne
ze starymi na wszystkich możliwych komórkach). W rekurencji to ograniczenie działa samo:
rywale są w każdym stanie posortowani, a suma głosów nie przekracza `T`.

**Przykład** (`T501_L2_pi98.npz`, 501 drzew, 2 klasy, `pi = 0.98`):
`threshold[:6] = [5, 7, 9, 11, 13, 14]`. Pięć jednogłośnych drzew wystarcza; przy jednym
głosie przeciw trzeba 7 za itd.

## Parametry

| Parametr | Domyślnie | Co zmienia | Więcej drzew, gdy… | Przyrostek nazwy | Źródło |
|---|---|---|---|---|---|
| `pi` | — (trzeba podać `pi` albo `table`) | wymagane P(zgodność z pełnym lasem) w chwili stopu; wybiera plik tablicy | `pi` rośnie | `_pi98` | artykuł |
| `table` | `None` | konkretny plik tablicy zamiast doboru po `T`, `l`, `pi` | — | — | kod |
| `multiclass` | `"full"` | `"pair"`: reguła tylko dla lidera i drugiej klasy na tablicy binarnej; działa dla dowolnej liczby klas, ale jest przybliżeniem | — (`pair` zwykle mniej) | `_pair` | dokument projektu, [[Opcje wspólne#multiclass]] |
| `order` | `"fixed"` | kolejność odpytywania drzew (`fixed` / `shuffled` / `random`) | — | `_shuf`, `_rand` | [[Opcje wspólne#order]] |
| `seed` | `None` | ziarno dla `shuffled` / `random` | — | — | kod |
| `name` | auto | własna nazwa w wynikach | — | — | kod |

`threshold` (gotowa tablica) można podać tylko z kodu, nie z configu.

```toml
[[methods]]
type = "ib_pruning"
pi = 0.98                  # → data/tablice/T501_L2_pi98.npz dla lasu 501 drzew, 2 klasy
# multiclass = "pair"      # zbiory z 4+ klasami
```

Brak tablicy dla danego `T` i `l` → metoda jest pomijana dla tego zbioru z ostrzeżeniem.
Nową tablicę generuje `generate_table(T, l, pi)` ([[ib_pruning#generate_table]],
[[Formaty danych#Tablice progów]]). Tablica w dawnym formacie `(T + 1)^(l − 1)` jest
odrzucana w `fit` z podpowiedzią, żeby ją przeliczyć.

## Różnice względem oryginału

| Artykuł | Tutaj | Rodzaj | Wpływ na wyniki |
|---|---|---|---|
| reguła stopu wyliczana z modelu urny | ta sama reguła, zapisana jako tablica progów `l − 1` wymiarów i czytana raz na głos | implementacja | brak (te same decyzje) |
| klasyfikatory pytane w losowej kolejności | domyślnie kolejność `rf.estimators_` — drzewa lasu losowego są i tak wymienialne; `order = "random"` daje losową kolejność dla każdej próbki | zmiana domyślna | `fixed` jest dużo szybszy w batchu; zgodność podobna |
| remis | remis po wszystkich `T` głosach liczy się jako **przegrana** lidera (ostrożnie: przy remisie nie przerywamy) | uzupełnienie | ważne tylko przy parzystym `T`; używaj nieparzystego |
| tylko pełna reguła dla `l` klas | `multiclass = "pair"`: tablica binarna dla pary lider – druga klasa | rozszerzenie z dokumentu projektu | działa dla 4+ klas, ale `agree_full` może spaść poniżej `pi` |

## Czego się spodziewać

- **`agree_full` zwykle wyraźnie powyżej `pi`** (np. 0,997 przy `pi = 0.98`): `pi` to
  minimalne prawdopodobieństwo zgodności w chwili stopu, a większość próbek jest daleko od
  granicy decyzyjnej i staje z dużym zapasem.
- Na zbiorze `binary_check` mediana liczby drzew to **5**, średnia ok. 23 (ok. 4,7% lasu).
- **Limit klas.** Rekurencja ma rzędu `C(T + l, l)` stanów: przy `T = 501` tablica dla
  3 klas liczy się ok. 40 s – 1,5 min, dla 4 jest niewykonalna. Dla 4+ klas użyj
  `multiclass = "pair"` albo mniejszego `T` ([[Ograniczenia]]).
- Przyspieszenie zależy od trybu: online prawie proporcjonalne do `trees_frac`, batch dużo
  mniejsze ([[Badania#Batch a online]]).

## W kodzie

- [[ib_pruning]] — `win_probability`, `p_same`, `table_shape`, `sorted_rests`,
  `generate_table`, `IBPruning`, `stop_ib`
- [[base#SequentialPruning]] — wspólna pętla wczesnego stopu
- Tablice w repozytorium: `T501_L2_pi98.npz`, `T501_L3_pi98.npz`, `T51_L2_pi95.npz`
