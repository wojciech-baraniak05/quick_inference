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

| Parametr | Domyślnie | Co zmienia | Więcej drzew, gdy… | Przyrostek nazwy | Źródło |
|---|---|---|---|---|---|
| `pi` | `0.99` | poziom ufności przedziału (`α = 1 − pi`) | `pi` rośnie | `_pi98` | artykuł (jako `α`) |
| `min_votes` | `None` → 15 / 30 / 45 dla `α` = 10⁻² / 10⁻³ / 10⁻⁴ (`exact`: 1) | najmniej odpytanych drzew przed stopem; przybliżenie normalne jest słabe dla małych `n` | `min_votes` rośnie — **na łatwych zbiorach to ono decyduje** | — | artykuł |
| `fpc` | `true` | poprawka na populację skończoną `ρ` (przedział zwęża się, gdy zostaje mało drzew) | `false` | — | artykuł (warianty G1 / G1-FPC) |
| `one_sided` | `true` | `false`: przedział dwustronny (`z_{α/2}`) | `false` | — | artykuł (G2 / G2-FPC) |
| `interval` | `"wald"` | `"exact"`: przedział Cloppera-Pearsona, sam nie pozwala przerwać za wcześnie, więc bez minimum | łatwe zbiory: `wald`; trudne: `exact` | `_cp` | **sugestia własna** (`exact`) |
| `order` | `"random"` | kolejność drzew; przedział zakłada losową próbę | — | `_rand` (domyślnie), `_shuf`, brak dla `fixed` | artykuł (algorytm 2), [[Opcje wspólne#order]] |
| `seed` | `0` | ziarno losowej kolejności (powtarzalne wyniki) | — | — | kod |
| `name` | auto | własna nazwa | — | — | kod |

Domyślne ustawienia (`fpc`, `one_sided`, `wald`) to wariant **G1-FPC**, który artykuł
nazywa GLEE.

```toml
[[methods]]
type = "glee"
pi = 0.98                 # GLEE_pi98_rand
# interval = "exact"      # GLEE_pi98_cp_rand
# order = "fixed"         # GLEE_pi98: szybszy batch
```

## Różnice względem oryginału

| Artykuł | Tutaj | Rodzaj | Wpływ na wyniki |
|---|---|---|---|
| parametr `α` | `pi = 1 − α` (jak w IB i HYPER); `α` zaokrąglane do 12 miejsc | konwencja | te same nazwy i kontrola `agree_full ≥ pi` dla wszystkich metod |
| wzór liczony dla każdego głosu | tablica `threshold[t_2]` liczona raz w `fit` (dolna granica rośnie z `t_1`, więc próg jest dokładny) | implementacja | brak |
| wiele klas: lider = 1, druga = 0 (przypis) | `p̂` i `n` z `t_1 + t_2`; FPC też na `t_1 + t_2`, przy `m` = cały las; minimum liczy **wszystkie** odpytane drzewa | uzupełnienie luki | dla 2 klas dokładnie reguła artykułu; dla wielu klas FPC trochę ostrożniejsze |
| `min_votes` 15 / 30 / 45 dla trzech `α` | dla `α` pomiędzy nimi bierzemy wartość ostrzejszą (większą) | uzupełnienie luki | np. `pi = 0.995` → 30 |
| losowe drzewo bez zwracania dla każdej próbki; autorzy w kodzie permutują zespół raz i startują od losowego indeksu | `order = "random"` (permutacja na próbkę); wariant autorów nie jest zaimplementowany; `fixed` i `shuffled` dostępne | zmiana domyślna względem reszty projektu | `random` jest wolniejszy w batchu |
| — | brak skrótu „wynik już przesądzony” (gdy reszta drzew nie zmieni zwycięzcy) | wierność artykułowi | czasem o kilka drzew więcej niż konieczne |
| — | `interval = "exact"` (Clopper-Pearson) | **sugestia własna** | patrz niżej |
| COMET: uczenie (MapReduce, lasy IVoting) | tylko reguła inferencji | zakres | projekt bada gotowy las ze scikit-learn |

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

## W kodzie

- [[glee]] — `glee_table`, `default_min_votes`, `alpha_from_pi`, `Glee`
- [[base#stop_pair]] — odczyt pary lider – druga klasa ([[base#stop_top]] z `k = 2`)
- Wykorzystywany też w [[Metoda własna OWN|OWN]] (`glee = true`) i [[Metody regresyjne|glee_reg]]
