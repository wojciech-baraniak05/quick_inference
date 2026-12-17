---
tags: [moduł, methods, metoda]
źródło: src/quick_inference/glee.py
aliases: [glee.py]
---

# glee — `src/quick_inference/glee.py`

> Opis metody: [[Metoda GLEE]]

**GLEE** — Gaussian Lazy Ensemble Evaluation (Basilico i in., COMET, ICDM 2011,
rozdz. II-C). Stop, gdy **dolna granica przedziału ufności** dla odsetka głosów lidera
(w pojedynku z drugą klasą) przekroczy 0.5. Przedział zakłada losową próbę drzew, więc
domyślna kolejność to `random`.

## alpha_from_pi
```python
def alpha_from_pi(pi) -> float
```
`round(1 - pi, 12)` — bez szumu (`1 - 0.99` daje `0.010000000000000009`, co zmieniałoby
[[#default_min_votes]]).

## Interval
`"wald"` (artykuł) | `"exact"` — przedział Cloppera-Pearsona, **sugestia własna**
(przyrostek nazwy `_cp`, [[base#_suffix]]). Przy jednomyślnych głosach przedział Walda
ma szerokość 0, więc o stopie decyduje samo `min_votes`; przedział dokładny daje minimum
z poziomu ufności (6 drzew przy `alpha = 0.02`).

## Voting
`"hard"` (artykuł: głosy drzew) | `"soft"` — odsetek lidera ze średnich prawdopodobieństw
klas w liściach drzew, **sugestia własna** (przyrostek `_soft`, [[base#_suffix]]; reguła:
[[#soft_stop]]).

## default_min_votes
```python
def default_min_votes(alpha, interval="wald") -> int
```
Minimalna liczba odpytanych drzew przed stopem. `"wald"`: wartość z artykułu (rozdz. II-C,
dobrana tam symulacją) — `15` dla `alpha ≥ 1e-2`, `30` dla `≥ 1e-3`, inaczej `45` (dla
pośrednich wartości — ostrzejsza). `"exact"`: `1`. Używana też przez
[[glee_regression#GleeRegression]] (`t_min`).

## glee_table
```python
def glee_table(T, alpha, min_votes=None, fpc=True, one_sided=True, interval="wald") -> IntArray
```
`threshold[t_2]` = najmniejsze `t_1`, przy którym wolno przerwać (`T + 1`: nigdy).
`min_votes` dotyczy tu `n = t_1 + t_2`; [[#Glee]] i [[own#Own]] liczą tablicę
z `min_votes = 1`, a minimum sprawdzają na wszystkich odpytanych drzewach.
1. `z` = kwantyl normalny `1 - alpha` (jednostronnie) albo `1 - alpha/2`.
2. Siatka `t_2 ∈ [0, T//2]` × `t_1 ∈ [0, T]`, `n = t_1 + t_2`, `p = t_1 / n`.
3. Połowa szerokości przedziału `delta = z * sqrt(p(1-p)/n)`.
4. `fpc` — poprawka na populację skończoną `sqrt((T-n)/(T-1))`, gdy `n > 0.05 T`
   (losujemy drzewa bez zwracania ze skończonego lasu).
5. Stop, gdy `n >= min_votes`, `n <= T` i `p - delta > 0.5`. `nan` (np. `alpha=0`) → brak
   stopu.
6. Dla każdego `t_2` pierwsze `t_1` spełniające warunek (`argmax`) albo `T + 1`.

`interval="exact"`: zamiast kroków 3–5 stop, gdy `t_1 > 0` i
`P(Bin(n, 1/2) >= t_1) < alpha` (dolna granica jednostronnego przedziału
Cloppera-Pearsona > 0.5), bez FPC.

Tablica ma tylko `T//2 + 1` wierszy — druga klasa nie może mieć więcej niż połowy głosów.

Wynik jest w cache po argumentach (`lru_cache(maxsize=64)`): wszystkie metody GLEE i OWN
z regułą GLEE o tych samych `T`, `alpha` i opcjach dostają **tę samą** tablicę, oznaczoną
[[memo#readonly]] (zapis → `ValueError`), więc żadna nie może jej zmienić pozostałym.

## soft_stop
```python
def soft_stop(S1, S2, n, T, alpha, min_votes, fpc=True, one_sided=True) -> BoolArray
```
Reguła GLEE dla `voting="soft"` po `n` drzewach. `S1 (m, l)` — sumy prawdopodobieństw klas
odpytanych drzew, `S2 (m, l, l)` — sumy iloczynów `p pᵀ`.
1. `n < min_votes` → brak stopu.
2. Lider `a` i druga klasa `b` z `S1` (remis → niższy indeks klasy).
3. Na drzewo `d = p_a − p_b`: średnia `d̄ = (S1_a − S1_b) / n`, wariancja z próby
   `(S2_aa + S2_bb − 2 S2_ab) / n − d̄²` (dzielnik `n`, jak `p(1−p)` w wersji hard; obcięta do 0).
4. `delta = z · sqrt(var / n)`, ta sama poprawka `fpc` co w [[#glee_table]]; stop, gdy
   `d̄ − delta > 0`. `nan` (`alpha = 0`) → brak stopu.

Tablica progów nie wchodzi w grę (stan jest ciągły), więc reguła jest liczona po każdym drzewie.

## GleeRule
```python
@dataclass(frozen=True)
class GleeRule:
    threshold: IntArray     # glee_table z min_votes = 1
    n_min: int              # min_votes albo default_min_votes
    @classmethod
    def build(cls, T, pi, min_votes=None, interval="wald", fpc=True, one_sided=True)
    def stop(self, votes) -> BoolArray
    def stop_one(self, votes) -> bool
```
Reguła stopu GLEE wspólna dla [[#Glee]] i [[own#Own]] (`glee=True`), żeby obie kopie nie
mogły się rozjechać. `build`: `alpha` z [[#alpha_from_pi]], `n_min = min_votes` albo
[[#default_min_votes]], `threshold = glee_table(T, alpha, 1, fpc, one_sided, interval)`.
`stop`: [[base#stop_top]] z `k = 2` (przedział patrzy tylko na lidera i drugą klasę) i suma
głosów (wszystkie odpytane drzewa, jak w artykule) `>= n_min`; `stop_one` analogicznie
([[base#stop_top_one]]).

## Glee
[[base#SequentialPruning]]; nazwa `GLEE_pi{pi}` + `_cp` dla `interval="exact"` + `_soft` dla
`voting="soft"` + przyrostek kolejności (domyślnie `_rand`).

### Glee — konstruktor
```python
Glee(pi=0.99, min_votes=None, fpc=True, one_sided=True, name=None, order="random", seed=0,
     interval="wald", voting="hard")
```
`pi ∈ (0.5, 1]`, `min_votes ≥ 1`, `interval` z [[#Interval]], `voting` z [[#Voting]];
`voting="soft"` z `interval="exact"` → `ValueError` (Clopper-Pearson potrzebuje liczby
głosów). `seed=0` → powtarzalne wyniki przy kolejności losowej.

### Glee._fit
`super()._fit(data)`, `rule = GleeRule.build(T, pi, min_votes, interval, fpc, one_sided)`
([[#GleeRule]]). Nie potrzebuje danych — tylko liczby drzew.
`voting="soft"` na baggingu modeli liniowych / MLP (członkowie [[trees#FastNet]] bez
rozkładów klas) → `ValueError` ([[base#ClassificationMethod._require_trees]]).

### Glee._stop_batch / _stop_one
`rule.stop` / `rule.stop_one` ([[#GleeRule]]). Tylko `voting="hard"`; `voting="soft"` bierze
z reguły tylko `n_min` ([[#soft_stop]]).

### Glee._votes_batch / _votes_one
`voting="hard"`: kod z [[base#SequentialPruning]] (`super()`). `voting="soft"`: ta sama pętla
[[base#ActiveSet]], ale z `proba=True` drzewa zwracają [[trees#FastTree.predict_proba]],
a metoda zbiera `S1` i `S2` (kompaktowane przy stopie) i woła [[#soft_stop]].
Zwraca `S1` jako „głosy”: `predict_batch` z [[base#ClassificationMethod]] bierze argmax średnich
prawdopodobieństw (przybliżenie `rf.predict`, więc właściwa miara to `agree_rf`),
a `predict_proba_batch` dzieli przez `n_used` bez zmian. Koszt: `S2` ma `l²` liczb na próbkę.

Zobacz też: [[own#Own]] (`glee=True`: alternatywa z HYPER).

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

Basilico, Munson, Kolda, Dixon, Kegelmeyer, *COMET: A Recipe for Learning and Using Large
Ensembles on Massive Data* (ICDM 2011, arXiv:1103.2068), rozdz. II-C. Opis metody:
[[Metoda GLEE]].

### Reguła

Głos drzewa to zmienna Bernoulliego, więc odsetek głosów klasy prowadzącej `p^` po `n`
głosach ma w przybliżeniu rozkład normalny. Głosowanie przerywamy, gdy dolna granica
jednostronnego przedziału ufności `1 - alpha` leży powyżej 0.5:

```
p^ - rho * delta > 0.5
delta = z_alfa * sqrt(p^ * (1 - p^) / n)
rho   = sqrt((m - n) / (m - 1))   jeśli n > 0.05 * m,   inaczej 1
```

`m` to liczba drzew. `rho` to poprawka na populację skończoną (FPC): drzewa są losowane
bez zwracania, więc niepewność maleje, gdy zostaje ich mało.

W artykule `alpha` to największa dopuszczalna częstość niezgodności z pełnym głosowaniem.
W kodzie podaje się `pi = 1 - alpha`, tak jak w IB i HYPER. `alpha` jest zaokrąglane do 12
miejsc, żeby błąd arytmetyki zmiennoprzecinkowej (`1 - 0.99 = 0.010000000000000009`) nie
wpływał na wybór `default_min_votes` ani na kwantyl.

Dla wielu klas (przypis 1 w artykule) klasa prowadząca jest traktowana jak klasa 1,
a druga w kolejności jak klasa 0: `p^ = t_1 / (t_1 + t_2)`, `n = t_1 + t_2` w przedziale
i w FPC. Minimalna liczba głosów liczy natomiast **wszystkie** odpytane drzewa, tak jak
w artykule („some minimum number of models have voted”), także głosy klas spoza pary.
FPC na `t_1 + t_2` zamiast na wszystkich drzewach daje przy wielu klasach słabszą poprawkę,
czyli ostrożniejszą regułę.

Kolejność drzew. Przedział ufności opisuje losową próbę z zespołu, a algorytm 2 artykułu
losuje kolejne drzewo bez zwracania dla każdej próbki. Dlatego `Glee` ma domyślnie
`order = "random"` i `seed = 0` (powtarzalne wyniki), a domyślna nazwa to `GLEE_pi98_rand`.
`order = "fixed"` zostaje jako wariant szybszy w batchu (nazwa `GLEE_pi98`). Autorzy w swojej
implementacji permutują zespół raz i zaczynają każdą próbkę od losowego indeksu; tego
wariantu kod nie ma.

### glee_table(T, alpha, min_votes, fpc, one_sided, interval)

```
threshold[t_2] = najmniejsze t_1, przy którym p^ - rho * delta > 0.5
            (T + 1, jeśli przy tym t_2 nie da się przerwać)
```

Przy ustalonym `t_2` dolna granica przedziału rośnie z `t_1`, więc próg wystarcza do
decyzji. Tablica jest jednowymiarowa, ma `T // 2 + 1` elementów (druga klasa nie może
mieć więcej niż połowę głosów) i jest liczona w `fit()` w czasie `O(T^2)`. Nie zależy od
liczby klas ani od danych.

- `min_votes`: przybliżenie normalne jest słabe dla małych `n`, więc stop jest dozwolony
  dopiero po tylu odpytanych drzewach. `None` oznacza wartość z artykułu
  (`default_min_votes`, rozdz. II-C, dobrana tam symulacją): 15, 30 i 45 dla `alpha` = 1e-2,
  1e-3 i 1e-4; dla pośrednich `alpha` brana jest wartość ostrzejsza (`pi = 0,98` daje 15).
  `Glee` liczy tablicę z `min_votes = 1` i sprawdza minimum osobno na sumie głosów
  (`GleeRule.n_min`); w samej `glee_table` parametr dotyczy `t_1 + t_2`.
- Dlaczego minimum tak często decyduje: przy jednomyślnych głosach (`p^ = 1`) przedział
  Walda ma szerokość 0, więc każda jednomyślna próbka staje dokładnie na `min_votes`.
  W `classification_all.parquet` (`pi = 0,98`) na łatwych zbiorach binarnych 70–100% próbek
  kończyło na 15. drzewie, a niezgodność z pełnym głosowaniem wynosiła ok. 0,4% przy
  dopuszczalnych 2%.
- `interval = "exact"` (**sugestia własna**, nie z artykułu; przyrostek `_cp`, np.
  `GLEE_pi98_cp_rand`): zamiast przedziału Walda jednostronny przedział Cloppera-Pearsona,
  czyli stop, gdy `P(Bin(t_1 + t_2, 1/2) >= t_1) < alpha`, bez FPC. Przedział dokładny sam
  nie pozwala przerwać przy małej liczbie głosów (jednomyślnie: od `n > log(alpha) / log(1/2)`,
  6 drzew dla `alpha = 0,02`), więc domyślne `min_votes` to 1. Przy `pi = 0,98` na
  `imbalanced` / `rare_event` średnio 8,5 / 6,1 drzewa zamiast 16,3 / 15,0 przy tej samej
  zgodności; na zbiorach trudnych przedział jest szerszy od Walda z FPC (np. `hard_nonlinear`
  52 drzewa zamiast 42, niezgodność 0,55% zamiast 0,78%).
- `fpc=False`: bez poprawki na populację skończoną (warianty G1, G2 z artykułu).
- `one_sided=False`: przedział dwustronny, `z_{alpha/2}` (warianty G2, G2-FPC).
- Ustawienia domyślne to G1-FPC, czyli reguła, którą artykuł nazywa GLEE.
- Dla `alpha = 0` (`pi = 1`) kwantyl jest nieskończony i w obliczeniach pojawia się `nan`.
  Porównanie z `nan` daje fałsz, więc taka metoda nigdy nie przerywa.

Odczyt: `stop_top` z `k = 2` używa `np.partition`, żeby wyciągnąć dwie największe liczby
głosów bez pełnego sortowania.

### Soft voting (`voting = "soft"`)

**Sugestia własna, nie z artykułu** (opisana w zgłoszeniu projektu). Artykuł liczy odsetek
głosów; tutaj zamiast głosu drzewo daje rozkład klas z liścia, a `p^` to średnia tych
prawdopodobieństw. Wariancja nie jest już `p^(1 − p^)` (głos nie jest zmienną Bernoulliego),
więc reguła bierze wariancję z próby dla `d = p_lider − p_druga` na drzewo:

```
d^ − rho * z_alfa * sqrt(var(d) / n) > 0
```

- Dla 2 klas `d = 2p − 1`, więc to dokładnie `p^ − rho * z * s / sqrt(n) > 0.5`, gdzie
  `s` to odchylenie prawdopodobieństwa lidera. Przy liściach czystych (0/1, drzewa bez
  ograniczenia głębokości) `s² = p^(1 − p^)` i wynik jest identyczny z `voting = "hard"`
  (test).
- Dla wielu klas `n` to wszystkie odpytane drzewa (w wersji hard `t_1 + t_2`), a `d`
  uwzględnia też masę prawdopodobieństwa innych klas.
- Predykcja to argmax średnich prawdopodobieństw, czyli to, co liczy `rf.predict` (soft
  voting), więc metoda przybliża `rf_sklearn`, nie `full_voting`.
- Sprawdzenie (2 klasy, 51 drzew, `max_depth = 4`, `pi = 0.95`): podobna liczba drzew
  (16,2 zamiast 16,4), `agree_rf` 0,994–0,998 zamiast 0,976–0,982.

Z COMET zaimplementowana jest tylko ta reguła. Uczenie (MapReduce, IVoting) dotyczy
budowy zespołu, a nie inferencji na gotowym lesie.
