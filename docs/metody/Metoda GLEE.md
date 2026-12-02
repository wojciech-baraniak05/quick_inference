---
tags: [metoda, klasyfikacja]
aliases: [GLEE, GLEE_pi98_rand, Gaussian Lazy Ensemble Evaluation]
źródło: "Basilico, Munson, Kolda, Dixon, Kegelmeyer, COMET: A Recipe for Learning and Using Large Ensembles on Massive Data, ICDM 2011, rozdz. II-C"
---

# GLEE (gaussowski przedział ufności)

## W skrócie

Zamiast liczyć prawdopodobieństwo a posteriori (jak IB i HYPER) GLEE traktuje odpytane
drzewa jak **losową próbę** z lasu i buduje przedział ufności dla odsetka głosów lidera.
Gdy cały przedział leży powyżej 0,5, lider wygra pełne głosowanie i można przerwać.
Nie potrzebuje danych ani pliku z tablicą i działa dla dowolnej liczby klas, ale nigdy
nie przerywa przed 15. drzewem (przy `pi = 0.98`).

## Jak działa

**Intuicja.** Głos drzewa to zmienna Bernoulliego (lider / nie lider). Po `n` głosach
odsetek głosów lidera `p̂` ma w przybliżeniu rozkład normalny. Jeśli nawet pesymistyczna
granica przedziału jest powyżej połowy, pozostałe drzewa nie odwrócą wyniku — z ufnością
`1 − α`.

**Krok po kroku.**
1. `fit`: tablica progów `threshold[t_2]` = najmniejsze `t_1`, przy którym dolna granica
   przedziału > 0,5. Zależy tylko od `T` i parametrów (kilka milisekund).
2. Predykcja: drzewa w **losowej** kolejności (domyślnie), po każdym głosie: czy odpytano
   już co najmniej `min_votes` drzew i czy `t_1 ≥ threshold[t_2]`.

**Wzory** (`α = 1 − pi`, `m` = liczba drzew):

```
stop, gdy  p̂ − ρ·δ > 0,5
δ = z_α · sqrt(p̂ (1 − p̂) / n)
ρ = sqrt((m − n) / (m − 1))   gdy n > 0,05·m,  inaczej 1     (poprawka na populację skończoną)
```

Dla wielu klas lider to „klasa 1”, druga w kolejności to „klasa 0”:
`p̂ = t_1 / (t_1 + t_2)`, `n = t_1 + t_2`.

## Parametry

| Parametr    | Domyślnie                                                       | Co zmienia                                                                                                                                          | Więcej drzew, gdy…                                           | Przyrostek nazwy                               | Źródło                                        |
| ----------- | --------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ | ---------------------------------------------- | --------------------------------------------- |
| `pi`        | `0.99`                                                          | poziom ufności przedziału (`α = 1 − pi`)                                                                                                            | `pi` rośnie                                                  | `_pi98`                                        | artykuł (jako `α`)                            |
| `min_votes` | `None` → 15 / 30 / 45 dla `α` = 10⁻² / 10⁻³ / 10⁻⁴ (`exact`: 1) | najmniej odpytanych drzew przed stopem; przybliżenie normalne jest słabe dla małych `n`                                                             | `min_votes` rośnie — **na łatwych zbiorach to ono decyduje** | —                                              | artykuł                                       |
| `fpc`       | `true`                                                          | poprawka na populację skończoną `ρ` (przedział zwęża się, gdy zostaje mało drzew)                                                                   | `false`                                                      | —                                              | artykuł (warianty G1 / G1-FPC)                |
| `one_sided` | `true`                                                          | `false`: przedział dwustronny (`z_{α/2}`)                                                                                                           | `false`                                                      | —                                              | artykuł (G2 / G2-FPC)                         |
| `interval`  | `"wald"`                                                        | `"exact"`: przedział Cloppera-Pearsona, sam nie pozwala przerwać za wcześnie, więc bez minimum                                                      | łatwe zbiory: `wald`; trudne: `exact`                        | `_cp`                                          | **sugestia własna** (`exact`)                 |
| `voting`    | `"hard"`                                                        | `"soft"`: `p̂` ze średnich prawdopodobieństw klas w liściach drzew zamiast z głosów ([[#Wariant własny: soft voting]]); tylko z `interval = "wald"` | — (podobnie)                                                 | `_soft`                                        | **sugestia własna** (zgłoszenie projektu)     |
| `order`     | `"random"`                                                      | kolejność drzew; przedział zakłada losową próbę                                                                                                     | —                                                            | `_rand` (domyślnie), `_shuf`, brak dla `fixed` | artykuł (algorytm 2), [[Opcje wspólne#order]] |
| `seed`      | `0`                                                             | ziarno losowej kolejności (powtarzalne wyniki)                                                                                                      | —                                                            | —                                              | kod                                           |
| `name`      | auto                                                            | własna nazwa                                                                                                                                        | —                                                            | —                                              | kod                                           |

Domyślne ustawienia (`fpc`, `one_sided`, `wald`) to wariant **G1-FPC**, który artykuł
nazywa GLEE.

```toml
[[methods]]
type = "glee"
pi = 0.98                 # GLEE_pi98_rand
# interval = "exact"      # GLEE_pi98_cp_rand
# voting = "soft"         # GLEE_pi98_soft_rand
# order = "fixed"         # GLEE_pi98: szybszy batch
```

## Różnice względem oryginału

| Artykuł                                                                                                             | Tutaj                                                                                                               | Rodzaj                                   | Wpływ na wyniki                                                               |
| ------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ----------------------------------------------------------------------------- |
| parametr `α`                                                                                                        | `pi = 1 − α` (jak w IB i HYPER); `α` zaokrąglane do 12 miejsc                                                       | konwencja                                | te same nazwy i kontrola `agree_full ≥ pi` dla wszystkich metod               |
| wzór liczony dla każdego głosu                                                                                      | tablica `threshold[t_2]` liczona raz w `fit` (dolna granica rośnie z `t_1`, więc próg jest dokładny)                | implementacja                            | brak                                                                          |
| wiele klas: lider = 1, druga = 0 (przypis)                                                                          | `p̂` i `n` z `t_1 + t_2`; FPC też na `t_1 + t_2`, przy `m` = cały las; minimum liczy **wszystkie** odpytane drzewa  | uzupełnienie luki                        | dla 2 klas dokładnie reguła artykułu; dla wielu klas FPC trochę ostrożniejsze |
| `min_votes` 15 / 30 / 45 dla trzech `α`                                                                             | dla `α` pomiędzy nimi bierzemy wartość ostrzejszą (większą)                                                         | uzupełnienie luki                        | np. `pi = 0.995` → 30                                                         |
| losowe drzewo bez zwracania dla każdej próbki; autorzy w kodzie permutują zespół raz i startują od losowego indeksu | `order = "random"` (permutacja na próbkę); wariant autorów nie jest zaimplementowany; `fixed` i `shuffled` dostępne | zmiana domyślna względem reszty projektu | `random` jest wolniejszy w batchu                                             |
| —                                                                                                                   | brak skrótu „wynik już przesądzony” (gdy reszta drzew nie zmieni zwycięzcy)                                         | wierność artykułowi                      | czasem o kilka drzew więcej niż konieczne                                     |
| —                                                                                                                   | `interval = "exact"` (Clopper-Pearson)                                                                              | **sugestia własna**                      | patrz niżej                                                                   |
| odsetek **głosów** lidera                                                                                           | `voting = "soft"`: średnie prawdopodobieństwo z liści, wariancja z próby                                            | **sugestia własna**                      | przybliża `rf.predict` zamiast hard votingu                                   |
| COMET: uczenie (MapReduce, lasy IVoting)                                                                            | tylko reguła inferencji                                                                                             | zakres                                   | projekt bada gotowy las ze scikit-learn                                       |

## Czego się spodziewać

- **Minimum decyduje na łatwych zbiorach.** Przy jednomyślnych głosach (`p̂ = 1`)
  przedział Walda ma szerokość 0, więc każda jednomyślna próbka staje dokładnie na
  `min_votes`. Na łatwych zbiorach binarnych 70–100% próbek kończy na 15. drzewie,
  a niezgodność z pełnym lasem to ok. 0,4% przy dopuszczalnych 2%. IB na tych samych
  danych potrafi przerwać po 5 drzewach.
- `interval = "exact"`: jednomyślne głosy kończą się po 6 drzewach (`pi = 0.98`). Na
  `imbalanced` / `rare_event` średnio 8,5 / 6,1 drzewa zamiast 16,3 / 15,0 przy tej samej
  zgodności; na zbiorach trudnych przedział jest szerszy (np. `hard_nonlinear` 52 drzewa
  zamiast 42, niezgodność 0,55% zamiast 0,78%).
- Działa na zbiorach z wieloma klasami, gdzie IB i HYPER (`full`) są pomijane.
- `pi = 1` daje metodę, która nigdy nie przerywa.

## Wariant własny: soft voting

**Sugestia własna, nie z artykułu** (`voting = "soft"`, nazwa `GLEE_pi98_soft_rand`;
zapowiedziana w zgłoszeniu projektu, do porównania z hard votingiem).

**Jak działa.** Drzewo zamiast głosu daje rozkład klas ze swojego liścia. `p̂` lidera to
średnia tych prawdopodobieństw, a ponieważ nie jest to już zmienna Bernoulliego, zamiast
`p̂(1 − p̂)` bierze się wariancję z próby. Dla wielu klas reguła patrzy na różnicę
`d = p_lider − p_druga` na drzewo:

```
stop, gdy  d̄ − ρ · z_α · sqrt(var(d) / n) > 0      i  n ≥ min_votes
```

Dla 2 klas to dokładnie `p̂ − ρ · z_α · s / √n > 0,5`. Lider i predykcja to argmax średnich
prawdopodobieństw odpytanych drzew, czyli to, co liczy `rf.predict` (`rf_sklearn`).

**Czego się spodziewać.**
- Drzewa bez ograniczenia głębokości mają czyste liście (0/1): przy 2 klasach wynik jest
  identyczny z `voting = "hard"`.
- Przy płytszych drzewach (`max_depth`) podobna liczba drzew, ale wyraźnie wyższe
  `agree_rf`: na teście (2 klasy, 51 drzew, `max_depth = 4`, `pi = 0.95`) 0,994–0,998
  zamiast 0,976–0,982. Właściwa miara to `agree_rf`, a nie `agree_full` (pełny las w hard
  votingu może się różnić od soft).
- Koszt predykcji nieco wyższy: drzewo zwraca wektor `l` prawdopodobieństw, a reguła trzyma
  sumy iloczynów (`l²` liczb na próbkę).
- `interval = "exact"` (Clopper-Pearson) wymaga liczby głosów, więc z `soft` jest błędem.

## W kodzie

- [[glee]] — `glee_table`, `soft_stop`, `default_min_votes`, `alpha_from_pi`, `Glee`
- [[base#stop_pair]] — odczyt pary lider – druga klasa ([[base#stop_top]] z `k = 2`)
- Wykorzystywany też w [[Metoda własna OWN|OWN]] (`glee = true`) i [[Metody regresyjne|glee_reg]]
