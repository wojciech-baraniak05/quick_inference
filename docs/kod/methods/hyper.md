---
tags: [moduł, methods, metoda]
źródło: src/quick_inference/hyper.py
aliases: [hyper.py]
---

# hyper — `src/quick_inference/hyper.py`

> Opis metody: [[Metoda HYPER]]

**HYPER** (Soto, Suárez, Martínez-Muñoz, NIPS 2016): instance-based pruning, w którym
a priori składu „urny” (ile z `T` drzew głosuje na każdą klasę) jest **szacowane z danych**
— z głosów OOB ([[calib_data#oob_votes]]) albo na zbiorze walidacyjnym
([[calib_data#val_votes]]). Odpytywanie drzew to losowanie z urny **bez zwracania**
(model hipergeometryczny).

Przy jednostajnym a priori HYPER daje tę samą tablicę co [[ib_pruning]].

## Stałe
| Nazwa | Rola |
|---|---|
| `MAX_CELLS = 2_000_000` | limit komórek jednej tablicy a priori: `(T+1)^(l-1)` w trybie `full`, `(T+1)^(k-1)` przy `multiclass = k` |
| `Rivals`, `RIVALS` | `"anonymous"` (domyślnie, uogólnienie dawnego `pair`) / `"identified"` (a priori dla podzbiorów klas) |
| `SmoothMode`, `SMOOTH_MODES` | `"mean"` (jak kod autorów) / `"mass"` (sugestia własna) |
| `PriorBalance`, `PRIOR_BALANCES` | `"none"` (artykuł) / `"balanced"` (sugestia własna) |

## A priori

Wiersze bez żadnego głosu (np. próbka bez drzew OOB) usuwa [[calib_data#nonempty_votes]]
(wspólne z [[softmax]]; do 2026-12-17 `_nonempty_votes` w tym module).

### leader_weights
```python
def leader_weights(votes, balance="none") -> FloatArray
```
Waga każdej próbki w histogramie a priori. `"none"`: 1. `"balanced"` (**sugestia własna**):
`1 / liczba próbek o tej samej klasie prowadzącej` (`argmax` głosów), więc każda klasa
prowadząca ma tę samą masę. Po co: gwarancja `pi` jest średnią po a priori, czyli po
próbkach; na danych niezbalansowanych HYPER staje po 1 drzewie i gubi 36–60% predykcji
klasy rzadkiej pełnego lasu (`agree_full_minclass`, [[evaluation]]).

### urn_composition
```python
def urn_composition(votes: IntArray, T: int) -> IntArray
```
Przeskalowuje głosy `(n, l)` do sumy dokładnie `T` (głosy OOB mają sumę ~`0.37 T`).
**Metoda największych reszt**: `floor(T * udział)`, a brakujące `0..l-1` głosów dostają
klasy o największych częściach ułamkowych.

### smooth_valid
```python
def smooth_valid(hist, valid, size, mode="mean") -> FloatArray
```
Wygładza histogram oknem `size` (`scipy.ndimage.uniform_filter`), ale **tylko po komórkach
`valid`** (możliwych składach). Dopełnianie zerami zaniżałoby składy przy brzegu — czyli
lasy bliskie jednomyślności, najważniejsze dla wczesnego stopu.
- `count` = odsetek dozwolonych komórek w oknie,
- `"mean"`: suma w oknie / liczba dozwolonych komórek okna (jak `smooth_matrix` autorów);
  przy brzegu część masy ginie,
- `"mass"`: każda komórka rozdziela swoją masę po równo między dozwolone komórki swojego
  okna — suma histogramu się nie zmienia (sugestia własna, nie z artykułu).
- Na końcu `clip(0)`, bo filtr potrafi dać `-1e-20`, a ujemne „prawdopodobieństwo” psuje
  całą tablicę (`nan`).

### composition_prior
```python
def composition_prior(comp, weight, T, smooth=5, smooth_mode="mean") -> FloatArray
```
Wspólny krok [[#prior_from_votes]] i [[#subset_priors]]: składy `comp (n, l)` o sumie `T`
→ histogram `(T+1,)^(l-1)` indeksowany głosami klas `1..l-1` (ostatnia klasa wynika
z sumy, `np.add.at` z wagami), `valid` = komórki o sumie ≤ `T`, wygładzanie
[[#smooth_valid]] przy `smooth > 1`, zerowanie niemożliwych komórek, normalizacja do 1.

### prior_from_votes
```python
def prior_from_votes(votes, T, smooth=5, smooth_mode="mean", balance="none") -> FloatArray
```
A priori dla `multiclass="full"`: [[#urn_composition]] → [[#composition_prior]] z wagami
[[#leader_weights]].

### _top_classes
Indeksy `k` klas o największej liczbie głosów `(n, k)`, w kolejności klas
(`argsort(-votes, kind="stable")`: przy remisie niższy indeks, więc lider jest zawsze wśród nich).

### topk_prior
```python
def topk_prior(votes, T, k=2, smooth=5, smooth_mode="mean", balance="none") -> FloatArray
```
A priori dla `multiclass = k`, `rivals = "anonymous"` (dla `k = 2` dawne `pair_prior`
z odwróconą osią): tablica `(l, *(T+1,)*(k-1))`, `prior[c, T_r1, …]` = rozkład głosów
`k − 1` rywali klasy `c` w urnie złożonej z niej i rywali (`c` niejawna, ostatnia).
Pierwsza `k` każdej próbki ([[#_top_classes]]) skalowana do `T`; próbka trafia do histogramu
każdej klasy z pierwszej `k`, z rywalami w pozostałych osiach. Klasa bez głosów przy `l > k`
jest w pierwszej `k` przypadkiem, więc nie trafia do własnego histogramu. Przy `k > 2` średnia
po permutacjach osi rywali (rywale anonimowi, rozkład symetryczny). Każda klasa wygładzana
osobno (okno `(1, smooth, …)`, maska sympleksu), normalizowana; klasa bez próbek dostaje
rozkład jednostajny.

### subset_priors
```python
def subset_priors(votes, T, k, smooth=5, smooth_mode="mean", balance="none") -> (subsets, priors)
```
A priori dla `rivals = "identified"`: `subsets (m, k)` — podzbiory klas (w kolejności klas,
posortowane leksykograficznie), które były pierwszą `k` którejś próbki; `priors (m, *(T+1,)*(k-1))`
— dla każdego [[#composition_prior]] w formacie `prior_from_votes` dla `k` klas. Próbki, w
których pierwsza `k` ma klasę bez głosów (przy `l > k`), są pomijane. Wagi
[[#leader_weights]] z wszystkich próbek.

### uniform_prior
```python
def uniform_prior(T, l, k=None) -> FloatArray
```
Jednostajne a priori w formacie [[#prior_from_votes]] (wszystkie składy o sumie `T`
równo) albo, z `k`, [[#topk_prior]] (`l` kopii `uniform_prior(T, k)`). Używane przez
[[own#Own]] do mieszania.

## Tablica progów

### _leader
```python
def _leader(votes) -> (c, top, rest)
```
Dla głosów `(n, l)`: indeks lidera (`argmax`, remis → niższy indeks), jego głosy i głosy
pozostałych klas `(n, l-1)` w kolejności klas (kolumny wszystkie poza `c`).

### hyper_table
```python
def hyper_table(prior, pi) -> IntArray
```
`threshold[c, <głosy pozostałych klas>]` = najmniejsza liczba głosów lidera `c`, od której
P(pełny las zgodzi się z liderem) ≥ `pi`.

Algorytm (programowanie dynamiczne „wstecz” po liczbie odpytanych drzew `s`):
1. Warstwa `s = T`: `h(t)` = a priori; `g_c(t)` = `h(t)` tylko dla składów, w których
   klasa `c` wygrywa **ściśle** (remis = niezgodność, jak w IB). Trzymane razem w `G`
   o kształcie `(l+1, …)`: `G[c] = g_c`, `G[l] = h`.
2. Dla `s = T-1, …, 1`: stan `t` po `s` zapytaniach powstaje ze stanu `t + e_i` po `s+1`,
   gdy ostatnie drzewo głosowało na `i` — z prawdopodobieństwem `(t_i + 1)/(s + 1)`
   (losowanie bez zwracania). Liczone tylko w pudełku indeksów ≤ `s+1`; stany spoza
   warstwy zerowane.
3. Dla każdego stanu warstwy: lider `c`, `top`, `rest`.
   - *rozstrzygnięty*: przewaga lidera > `T - s` (reszta głosów nic nie zmieni),
   - *pewny*: `h > 0` i `g_c >= pi * h` (czyli P(zgodność | t) ≥ `pi`),
   - pozostałe stany są *niepewne* → `threshold[c, rest] = max(…, top + 1)`
     (`np.maximum.at`).
4. Wynik: dla każdego `rest` próg jest powyżej wszystkich niepewnych stanów.

`G` to zwykłe prawdopodobieństwa (suma `h` w warstwie = 1), więc nie ma problemu
z przepełnieniem jak przy liczbach kombinacji.

### topk_table
```python
def topk_table(prior, pi) -> IntArray
```
Dla [[#topk_prior]]: dla każdej klasy `c` [[#hyper_table]] na urnie `k` klas z `c` jako
**ostatnią** (przy remisie liderem jest w `hyper_table` niższy indeks, więc tablica `[k-1]`
obejmuje tylko stany ze ścisłą przewagą `c`). Na końcu wymusza `t_1 > max(rywale)`: przy
remisie lider nie jest wyznaczony. Kształt `(l, *(T+1,)*(k-1))`.

### subset_tables
```python
def subset_tables(priors, pi, T, k) -> IntArray
```
Dla [[#subset_priors]]: `hyper_table` każdego podzbioru, kształt `(m + 1, k, *(T+1,)*(k-1))`;
ostatnia tablica, z jednostajnego a priori (reguła IB), jest dla podzbiorów nieobecnych w
danych kalibracji.

### stop_hyper
Stop, gdy `top >= threshold[(c, *rest.T)]` (wsadowo, przez [[#_leader]]).

### stop_hyper_top
[[base#top_votes]] → `t_1 ≥ … ≥ t_k`; stop, gdy `t_1 >= threshold[argmax, t_2, …, t_k]`.

### subset_keys / stop_hyper_subsets
Klucz podzbioru = indeksy klas jako cyfry w systemie o podstawie `l` (rosnące dla podzbiorów
posortowanych leksykograficznie). Odczyt: pierwsza `k` próbki → klucz → `np.searchsorted`
w `SubsetUrn.keys` (brak → tablica jednostajna), dalej jak [[#stop_hyper]] na głosach tych `k`
klas w kolejności klas.

## Rodzaje urny
Strategia wybierana w [[#Hyper._fit]] z `multiclass` i `rivals`; zastępuje dawne rozgałęzienia
`if mode == …` w pięciu miejscach (`Hyper._fit` dwa razy, `_stop_batch`, `_stop_one`,
`Own._adjust_prior`). Nowy kształt a priori to nowa podklasa, bez zmian w `Hyper`.

### Urn
Klasa bazowa: `Urn(T, l, k)`, atrybut klasy `kind` (rodzaj w kluczu [[memo#forest_memo]]
tablicy) i metody:

| metoda | zwraca |
|---|---|
| `prior(votes, smooth, smooth_mode, balance)` | a priori z głosów kalibracji |
| `uniform()` | jednostajne a priori w tym samym formacie (dla [[own#Own._adjust_prior]]) |
| `table(prior, pi)` | tablica progów |
| `stop(votes, threshold)` | maska stopu `(n,)` |
| `stop_one(votes, threshold)` | stop jednej próbki (`bool`) |

### FullUrn
`multiclass="full"` (`kind="full"`, `k = l`): [[#prior_from_votes]], `uniform_prior(T, l)`,
[[#hyper_table]], [[#stop_hyper]]; `stop_one` liczy lidera przez `argmax` i `np.delete`.

### TopKUrn
`multiclass=k`, `rivals="anonymous"` (`kind="anonymous"`): [[#topk_prior]],
`uniform_prior(T, l, k)` (osobno każda klasa lidera), [[#topk_table]], [[#stop_hyper_top]];
`stop_one` sortuje głosy.

### SubsetUrn
`multiclass=k`, `rivals="identified"` (`kind="identified"`): [[#subset_priors]] — `prior()`
zapisuje też w urnie `subsets` i ich klucze `keys` ([[#subset_keys / stop_hyper_subsets]]),
jedyny stan zależny od trybu; `uniform_prior(T, k)` (to samo dla każdego podzbioru),
[[#subset_tables]], [[#subset_keys / stop_hyper_subsets|stop_hyper_subsets]].

### URNS
`{"anonymous": TopKUrn, "identified": SubsetUrn}`: urna dla `rivals` przy `multiclass = k`.

## Hyper
[[base#SequentialPruning]] z tablicą z a priori. Nazwa: `HYPER_pi{pi}` + `_top{k}` + `_id` +
`_mass` + `_bal` + `_val` + przyrostek kolejności. Przyrostki składa `_variant_suffix()`, wspólna
z [[own#Own]], która nadpisuje `_default_name` innym przedrostkiem.

### Hyper — konstruktor
```python
Hyper(pi=0.99, n_prior=20000, smooth=5, name=None, order="fixed", seed=None,
      multiclass="full", calib="oob", smooth_mode="mean", prior_balance="none",
      rivals="anonymous")
```
Waliduje `pi ∈ (0, 1]` ([[params#check_pi]]), `multiclass` ([[params#check_multiclass]]),
`rivals`, `calib`, `smooth_mode` i `prior_balance` ([[params#check_choice]]);
`rivals="identified"` przy `multiclass="full"` → `ValueError`. Nazwa dostaje `_bal` przy
`prior_balance="balanced"`. `n_prior` — ile próbek użyć do szacowania a priori.

### _adjust_prior
Hak dla podklas: domyślnie zwraca a priori bez zmian. [[own#Own]] go nadpisuje (miesza
a priori z jednostajnym); regułę GLEE sprawdza osobno w `_stop_batch` / `_stop_one`.

### Hyper._fit
1. `super()._fit(data)`.
2. Dane kalibracji z [[base#FitData]]: `calib="val"` — `data.val`, `calib="oob"` —
   `data.train` (brak → `ValueError`).
3. `self.k` = `l` (`full`) albo `min(k, l)` ([[params#top_k]]); `(T+1)^(k-1) > MAX_CELLS` →
   `ValueError` z podpowiedzią „mniejsze `multiclass`”.
4. Głosy: [[calib_data#val_votes]] albo [[calib_data#oob_votes]] (`n_prior` próbek).
5. `urn` = [[#FullUrn]] (`multiclass="full"`) albo `URNS[rivals]` ([[#TopKUrn]],
   [[#SubsetUrn]]); `prior = _adjust_prior(urn.prior(…))`, `threshold = urn.table(prior, pi)`.
   Tablica jest liczona raz na las ([[memo#forest_memo]], klucz: `urn.kind`, `pi`, `T`, `k`
   i [[memo#array_key]] a priori), więc warianty o tym samym a priori (np. [[own#Own]]
   z `glee` i bez) dzielą jedną tablicę (tylko do odczytu).

### Hyper._stop_batch / _stop_one
`urn.stop(votes, threshold)` / `urn.stop_one(votes, threshold)` ([[#Rodzaje urny]]).

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

Soto, Suárez, Martínez-Muñoz, *An urn model for majority voting in classification
ensembles*, NIPS 2016. Opis metody i różnic względem IB:
[[Metoda HYPER]].

### Model

Las dla jednej próbki to urna z `T` kulami (drzewa) w `l` kolorach (klasy). Skład urny
`T = (T_1..T_l)` jest nieznany, a odpytywanie drzew to losowanie bez zwracania. Po
zebraniu głosów `t` rozkład a posteriori składu (wzór (2) artykułu) to

```
P(T | t)  ~  C(T_1, t_1) * ... * C(T_l, t_l) * P(T)
```

`P*(t, T)` (wzór (3)) to suma `P(T | t)` po składach, w których wygrywa ta sama klasa co
w `t`. Głosowanie przerywamy, gdy `P*(t, T) >= pi`. IB pruning to ten sam model
z jednostajnym `P(T)`. Tutaj `P(T)` jest szacowane z głosów out-of-bag (z `calib="val"`:
z głosów na zbiorze walidacyjnym, [[calib_data#Szczegóły implementacji|calib_data: Szczegóły implementacji]]), więc tablica progów zależy od danych i jest
liczona w `fit()`, a nie czytana z pliku.

### prior_from_votes(votes, T, smooth) — a priori z głosów

Rozdz. 2.2 artykułu. Wynik to tablica o kształcie `(T+1,)^(l-1)`:
`prior[T_1, ..., T_{l-1}]`, gdzie `T_l = T - (T_1 + ... + T_{l-1})`. Komórki o sumie
większej niż `T` mają 0.

Kroki:

1. Próbki bez żadnego głosu out-of-bag są pomijane.
2. Głosy każdej próbki są skalowane do zespołu `T` drzew: `T_i ~ T * votes_i / sum(votes)`.
   Głosy walidacyjne (`calib="val"`) sumują się już do `T` i zostają bez zmian.
   Zaokrąglenie jest metodą **największych reszt**: najpierw `floor`, potem brakujące
   głosy (od 0 do `l - 1`) dostają klasy o największej części ułamkowej. Dzięki temu suma
   wychodzi dokładnie `T`.
3. Z przeskalowanych składów powstaje histogram.
4. Histogram jest wygładzany oknem przesuwnym o szerokości `smooth` (artykuł: 5; 0 lub 1
   wyłącza wygładzanie) funkcją `smooth_valid`: wartość komórki to suma histogramu w oknie
   podzielona przez liczbę **składów możliwych** (suma <= `T`) w tym oknie. Przy brzegu okno
   jest więc obcinane, a nie dopełniane zerami; tak działa `smooth_matrix` w kodzie autorów
   (github.com/vsoto/majority-ibp-prior). Dopełnianie zerami zaniżało składy bliskie
   jednomyślności (masa 0,50 spadała do 0,375) i przy trzech klasach faworyzowało ostatnią
   klasę, bo okno jest kwadratem we współrzędnych dwóch pierwszych klas. Filtr potrafi
   zostawić wartości rzędu `-1e-20` zamiast 0, a ujemne „prawdopodobieństwo” dawało `nan`
   w całej tablicy progów, stąd `np.clip(..., 0, None)`.
5. Składy niemożliwe (suma > `T`) mają 0, a całość jest normalizowana do sumy 1.

**`smooth_mode = "mass"`: sugestia własna, nie ma jej w artykule ani w kodzie autorów.**
Wariant autorów (`"mean"`, domyślny) nadal gubi część masy przy brzegu: skład jednomyślny
trafia do trzech komórek z wagami 1/3, 1/4 i 1/5, czyli zostaje 78% jego masy, a skład ze
środka zakresu zachowuje całość. Po normalizacji udział próbek jednomyślnych spada (w teście
z połową próbek jednomyślnych: 0,44 zamiast 0,50). W wariancie `"mass"` kolejność działań
jest odwrócona: histogram jest najpierw dzielony przez liczbę składów możliwych w oknie
każdej komórki, a dopiero potem sumowany po oknie. Każda komórka rozdziela więc swoją masę
po równo między składy możliwe w swoim oknie, suma histogramu się nie zmienia, a udział
próbek jednomyślnych i udział każdej klasy zostają takie jak w danych (0,50 w tym samym
teście; przy trzech klasach 1/3 na klasę zamiast 0,331 / 0,331 / 0,339). Dalej niż 4 komórki
od brzegu oba warianty dają to samo. Domyślne nazwy dostają przyrostek `_mass`
(`HYPER_pi98_mass`, `HYPER_pi98_top2_mass_val`); parametr mają `Hyper` i `Own`, działa też
z `multiclass = k`.

**`prior_balance = "balanced"`: sugestia własna, nie ma jej w artykule.** Gwarancja `pi`
z tablicy progów jest średnią po rozkładzie a priori, czyli po próbkach, a nie osobno dla
każdej klasy. Na danych niezbalansowanych a priori to prawie same jednomyślne składy klasy
częstej: po jednym głosie na nią `P*(t, T) >= pi`, więc metoda staje po 1 drzewie i gubi
predykcje klasy rzadkiej pełnego lasu. W `classification_all.parquet` (`pi = 0,98`)
`HYPER_pi98` odrzucał 36% (`imbalanced`), 40% (`multi_rare_class`) i 60% (`rare_event`)
takich predykcji (recall 0,087 → 0,055, 0,176 → 0,107, 0,017 → 0,006), a średnia
zgodność wynosiła i tak ok. 0,999. W wariancie `"balanced"` próbka wchodzi do histogramu
z wagą `1 / (liczba próbek o tej samej klasie prowadzącej)` (`leader_weights`), więc każda
klasa prowadząca ma tę samą masę i gwarancja jest średnią po klasach. Próbny przebieg (seed 1):
`dis_minor` HYPER 0,25 / 1,0 / 0,235 → 0 / 0 / 0,002, ale ogólna niezgodność rośnie
(`imbalanced` 0,13% → 1,0%, `hard_nonlinear` 1,9% → 2,6%, czyli ponad `1 - pi`). W `Own`
(`lam = 0,5`) ta sama zmiana usuwa straty klasy rzadkiej (0,062 / 0,053 → 0 / 0,002)
bez wzrostu ogólnej niezgodności. Przyrostek `_bal`; parametr mają `Hyper` i `Own`, działa
też z `multiclass = k`. Stratę klasy rzadkiej pokazuje metryka `agree_full_minclass`
(najmniejsza po klasach pełnego lasu zgodność, `analysis/metrics.py`, `evaluation.py`).

### hyper_table(prior, pi) — tablica progów

```
threshold[c, <głosy pozostałych klas w kolejności klas>] =
    najmniejsza liczba głosów klasy prowadzącej c, od której P*(t, T) >= pi
```

A priori nie jest symetryczne, więc klasy nie są wymienne i **każda klasa prowadząca ma
własną tablicę** (pierwszy wymiar `threshold`). Głosy pozostałych klas są w kolejności klas,
bez sortowania.

Sposób liczenia. Niech

- `h(t)` = prawdopodobieństwo, że po `s = suma(t)` zapytaniach liczby głosów to `t`, czyli
  suma po składach `T` z `P(T) * P(t | T)` (rozkład hipergeometryczny),
- `g_c(t)` = ta sama suma, ale tylko po składach, w których klasa `c` ma **ściśle** najwięcej
  głosów.

Wtedy `P*(t, T) = g_c(t) / h(t)` dla `c` = klasa prowadząca w `t`. Obie funkcje spełniają
tę samą rekurencję: stan `t` po `s` zapytaniach powstaje ze stanu `t + e_i` po `s + 1`
zapytaniach, gdy ostatnie zapytane drzewo głosowało na klasę `i`, a każde z `s + 1` drzew
jest ostatnim z tą samą szansą:

```
f(t) = suma_i (t_i + 1) / (s + 1) * f(t + e_i)
```

z warunkiem brzegowym dla kompletu głosów: `h(T) = P(T)`. Kod idzie więc warstwami od `T`
głosów w dół; stanów jest `C(T + l, l)`.

Jak to wygląda w kodzie:

- `G` ma kształt `(l + 1, *prior.shape)`: `G[c]` to `g_c`, a `G[l]` to `h`. Stan jest
  indeksowany głosami pierwszych `l - 1` klas; głosy ostatniej klasy wynikają z numeru
  warstwy `s` (`s - suma`).
- Wartości są zwykłymi prawdopodobieństwami (suma `h` po warstwie to 1), więc nie trzeba
  ich skalować ani liczyć silni. Wcześniejsza wersja liczyła `P(T) * T_1! ... T_l!`
  względem największej wartości; dla `T` powyżej ok. 1000 składy bliskie remisu
  zaokrąglały się wtedy do zera i progi wychodziły za niskie.
- Krok rekurencji to dodanie przesuniętych kopii `G` z wagami `t_i + 1`: głos dla klasy `i`
  przesuwa indeks `i` o jeden, a głos dla ostatniej klasy zostawia indeksy bez zmian.
- W warstwie `s` liczone są tylko komórki o indeksach `<= s + 1`; dalsze mają sumę większą
  niż `s + 1` i są już zerami.
- Stan jest „zły”, jeśli `P* < pi`. Wyjątek: gdy przewaga lidera jest większa niż liczba
  pozostałych głosów (`pewne`), wynik jest przesądzony niezależnie od a priori.
- **`P*` nie musi być monotoniczne** w liczbie głosów lidera. Próg jest więc ustawiany za
  ostatnim złym stanem (`np.maximum.at(threshold, ..., top + 1)`), dzięki czemu każde
  przerwanie spełnia `P* >= pi`.
- Stany niemożliwe według a priori (`h = 0`) są złe, czyli nie przerywają głosowania.

Remis na końcu głosowania to przegrana lidera, tak jak w IB pruning, w dokumencie projektu
(„ściśle więcej głosów”) i w kodzie autorów. Przy jednostajnym a priori reguła HYPER jest
więc identyczna z IB dla każdej liczby klas i każdego `T`. `full_voting` rozstrzyga remis
niższym indeksem klasy, więc przy remisie w pełnym zespole reguła jest ostrożna.

### Odczyt i ograniczenia

- `_leader(votes)` zwraca dla każdej próbki indeks klasy prowadzącej (remis: niższy
  indeks), jej głosy i głosy pozostałych klas w kolejności klas. Te trzy rzeczy są
  indeksem do `threshold`.
- `MAX_CELLS = 2 000 000` ogranicza rozmiar a priori `(T+1)^(l-1)` (przy `multiclass = k`:
  `(T+1)^(k-1)`). Dla 501 drzew przechodzą 2 i 3 klasy; przy większej liczbie `fit` zgłasza
  `ValueError`, a benchmark pomija metodę dla tego zbioru.
- `Hyper(n_prior=...)`: ile losowych próbek uczących (z `calib="val"`: walidacyjnych)
  użyć do głosów (`None` = wszystkie).
- `Hyper(calib="val")`: a priori z głosów na zbiorze walidacyjnym zamiast out-of-bag
  ([[calib_data#Szczegóły implementacji|calib_data: Szczegóły implementacji]]). Nazwa dostaje przyrostek `_val` przed przyrostkiem kolejności, np.
  `HYPER_pi98_top2_val_rand`.
- `Hyper._adjust_prior(prior)` to miejsce, w którym podklasa zmienia a priori (metoda
  własna, [[own#Szczegóły implementacji|own: Szczegóły implementacji]]). W `Hyper` nic nie robi.

### multiclass = k — lider i k − 1 najsilniejszych rywali

Reguła z [[base#Reguła dla lidera i k − 1 rywali|base: Reguła dla lidera i k − 1 rywali]]
wymaga a priori dla `k` klas. Artykuł go nie definiuje dla wybranych klas, więc poniższe jest
założeniem projektu. `k = 2` to dawne `multiclass = "pair"`: te same tablice i predykcje,
nazwa `_top2` zamiast `_pair`.

**`rivals = "anonymous"` (domyślnie).** `topk_prior(votes, T, k)` zwraca tablicę
`(l, *(T+1,)*(k-1))`: `prior[c, T_r1, …, T_r(k-1)]` to rozkład głosów rywali klasy `c` w urnie
złożonej z niej i jej `k − 1` rywali (`T_c = T − suma`).

1. Dla każdej próbki brane jest `k` klas o największej liczbie głosów, a ich głosy są
   skalowane do `T` tą samą metodą największych reszt co w [[#prior_from_votes(votes, T, smooth) — a priori z głosów|prior_from_votes(votes, T, smooth) — a priori z głosów]]
   (`urn_composition`).
2. Próbka trafia do histogramu **każdej** klasy z pierwszej `k`, z głosami pozostałych
   `k − 1` jako rywali. Przy `l > k` klasa bez żadnego głosu jest w pierwszej `k` przypadkiem
   (remis zer), więc nie trafia do własnego histogramu (jako rywal z zerem głosów — tak).
3. Rywale nie mają tożsamości: histogram jest uśredniany po permutacjach osi rywali
   (`(k − 1)!` permutacji), więc tablica jest symetryczna i odczyt może brać rywali
   posortowanych malejąco.
4. Każda klasa jest wygładzana oknem `smooth` (tylko po osiach rywali, w obrębie składów o
   sumie ≤ `T`) i normalizowana. Klasa, która nigdy nie była w pierwszej `k`, dostaje
   rozkład jednostajny (czyli regułę IB).

`topk_table(prior, pi)` liczy dla każdej klasy tablicę `hyper_table` urny `k` klas
i zwraca `threshold[c, t_r1, …]`. Dwa szczegóły:

- klasa `c` jest w urnie **ostatnia** (oś niejawna, tablica `[k − 1]`): przy remisie w głosach
  `hyper_table` uznaje za lidera klasę o niższym indeksie, więc tablica `c` obejmuje tylko
  stany ze ścisłą przewagą `c`. Remis w pełnym zespole to przegrana lidera niezależnie od
  pozycji klasy ([[#hyper_table(prior, pi) — tablica progów|hyper_table(prior, pi) — tablica progów]]),
- próg jest podnoszony do co najmniej `max(rywale) + 1`: przy remisie w głosach lider nie
  jest wyznaczony, więc stop wymaga ścisłej przewagi.

Odczyt (`stop_hyper_top`): lider to `argmax` głosów, rywale to `k − 1` kolejnych
największych liczb głosów. Dla dwóch klas i nieparzystego `T` `k = 2` daje to samo co
`multiclass = "full"`. Koszt: `l` tablic `(T+1)^(k-1)` (limit `MAX_CELLS` na jedną).

**`rivals = "identified"` — liczy się długo.** `subset_priors` szacuje osobne a priori
(format [[#prior_from_votes]] dla `k` klas) dla każdego podzbioru `k` klas, który był pierwszą
`k` którejś próbki; próbki z klasą bez głosów w pierwszej `k` są pomijane. `subset_tables`
liczy dla każdego `hyper_table` (wszystkie klasy podzbioru jako liderzy) i dokłada tablicę z
jednostajnego a priori dla podzbiorów nieobecnych w danych. Odczyt (`stop_hyper_subsets`):
podzbiór pierwszej `k` próbki → jego tablica → jak `stop_hyper`. Przy `k = l` to dokładnie
`multiclass = "full"`. Koszt: do `C(l, k)` wywołań `hyper_table` (20 klas, `k = 3`: do 1140)
i tyle samo tablic `k · (T+1)^(k-1)` w pamięci, więc `fit` trwa wielokrotnie dłużej niż przy
rywalach anonimowych.
