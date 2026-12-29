---
tags: [konfiguracja]
aliases: [config.toml, Ustawienia]
---

# Konfiguracja (`config.toml`)

Wszystkie parametry badania są w `config.toml` w katalogu głównym — w kodzie nie trzeba
niczego zmieniać. Inny plik podaje się argumentem (ścieżka względna jest szukana najpierw
w bieżącym katalogu, potem w katalogu głównym repozytorium):

```powershell
python -m benchmark configs/agreement/binary/all.toml
```

Z `--resume` (albo `skip_existing = true` w `[benchmark]`) metody, których wiersze
z tymi samymi ustawieniami przebiegu już są w `out_file`, nie są liczone ponownie, a las,
dla którego nic nie zostało, nie jest nawet trenowany — po dopisaniu jednej metody do
configu liczy się tylko ona:

```powershell
python -m benchmark configs/agreement/binary/all.toml --resume
```

Zastrzeżenie: `time_s` (i `speedup_vs_*`) metod doliczonych w ten sposób pochodzi z innej
sesji niż czasy metod już zapisanych, więc do końcowych pomiarów czasu lepiej policzyć
wszystko od nowa (bez `--resume`). Metody, które na danym zbiorze zawsze odpadają w `fit`
(np. pełne tablice IB przy 20 klasach), nigdy nie trafiają do pliku, więc ich las jest
trenowany przy każdym wznowieniu (i od razu pomijany).

Przebiegi trafiają od razu po policzeniu do plików części (`<out_file>.parts/`), a na końcu
są scalane z `out_file` jednym zapisem ([[storage]]). Przerwany benchmark nie traci gotowych
przebiegów: następne uruchomienie z tym samym `out_file` najpierw je scala.
Do pliku innego formatu (np. sprzed 2026-12-03) benchmark nie dopisuje: kończy się błędem
na starcie i trzeba podać nowy `out_file` ([[storage#Wersja formatu]]).

Plik czyta [[config#load_config]] (`benchmark/config.py`) do obiektu
`Config` z polami o nazwach kluczy (`cfg.seeds`, `cfg.modes`, `cfg.methods`, …).

## Przykład z komentarzami

```toml
seed = 1                              # tylko dla data_generate

[benchmark]
task = "classification"               # albo "regression": las regresyjny i metody *_reg
datasets = ["generated/binary"]       # foldery (wszystkie *.parquet) lub pliki, względem data/
out_file = "results/binary.parquet"   # względem data/; wszystkie przebiegi w jednym pliku
drop_columns = ["year", "CO"]         # kolumny zbiorów, które nie są cechami
modes    = ["batch", "online"]
seeds    = [1, 2]                     # powtórzenia: seed = podział danych ORAZ las
folds    = 5                          # K-fold na seed (0 = jeden podział train/test)
test_size = 0.3                       # tylko przy folds = 0
val_size  = 0.0                       # > 0: zbiór walidacyjny dla calib = "val" (część całego zbioru)
val_forest = "separate"               # albo "shared" (rozdz. Zbiór walidacyjny)
n_online  = 500                       # pierwsze n_online próbek X_test w trybie online
n_repeats = 1                         # pomiar czasu: mediana z n_repeats uruchomień
sklearn_soft_voting = true            # czy dodać rf_sklearn (i kolumny *_rf)
save_proba = true                     # rozkład głosów do metryk probabilistycznych
skip_existing = false                 # true = jak --resume: pomiń wiersze już zapisane w out_file

[forest]
n_trees   = 501
max_depth = 5                         # "none" albo brak klucza → bez limitu głębokości
class_weight = "none"                 # klasyfikacja: "none" | "balanced" | "balanced_subsample" (bagging: "none" | "balanced")
model = "rf"                          # "rf" | "bagging_lr" | "bagging_linsvc" | "bagging_mlp<N>[x<M>...]"
bag_max_features = 0.7                # bagging: udział cech każdego członka, (0, 1]; przy "rf" bez znaczenia

[forest.per_dataset.binary_multi_features]   # nadpisanie dla jednego zbioru (nazwa pliku bez .parquet)
max_depth = "none"                    # klucze jak w [forest] (n_trees, max_depth, ...); brak → wartość z [forest]

[forest.per_dataset.imbalanced]
class_weight = ["none", "balanced"]   # lista = osobny las dla każdej wartości (warianty lasu)

[[methods]]                           # jeden blok = jedna metoda
type = "full_voting"

[[methods]]
type = "ib_pruning"
pi = 0.98                             # → tablica T{n_trees}_L{l}_pi98.npz
# table = "T501_L2_pi98.npz"          # albo konkretny plik
# name = "IB_moja_nazwa"              # opcjonalna nazwa w wynikach
# enabled = false                     # wyłącza blok bez kasowania

[[methods]]                           # --- regresja: używane tylko przy task = "regression"
type = "full_averaging"

[[methods]]
type = "glee_reg"
pi = 0.98
delta_std = 0.05
```

Parametry każdej metody: notatki w [[Przegląd metod]].

## Sekcje i klucze

| Sekcja | Klucze |
|---|---|
| poziom główny | `seed`: ziarno generowania zbiorów syntetycznych |
| `[benchmark]` | `task` (domyślnie `classification`), `datasets`, `drop_columns` (domyślnie pusta lista), `out_file`, `modes`, `seeds`, `folds` (domyślnie 0), `test_size` (wymagany tylko przy `folds = 0`), `val_size` (domyślnie 0), `val_forest`, `n_online`, `n_repeats`, `sklearn_soft_voting`, `save_proba` (domyślnie `true`), `skip_existing` (domyślnie `false`) |
| `[forest]` | `n_trees`, `max_depth`, `class_weight` (domyślnie `"none"`), `model` (domyślnie `"rf"`), `bag_max_features` (domyślnie `0.7`) |
| `[forest.per_dataset.<zbiór>]` | opcjonalne nadpisanie dowolnego z kluczy `[forest]` dla jednego zbioru |
| `[[methods]]` | `type`, opcjonalnie `name` i `enabled`, reszta to parametry konstruktora metody |

Brak klucza w pliku daje `KeyError` w `load_config`, poza wymienionymi wyżej
wartościami domyślnymi.

## Zasady

- **`task`** wybiera rodzaj lasu (`RandomForestClassifier` / `RandomForestRegressor`).
  Bloki `[[methods]]` drugiego zadania są pomijane, więc oba zestawy mogą stać w jednym
  pliku. Przełączenie na regresję to zmiana `task`, `datasets` i `out_file`.
- **Bloki metod.** Wszystkie pola poza `type` i `enabled` idą do konstruktora klasy
  (`IBPruning(pi=0.98)`); literówka w nazwie parametru daje czytelny błąd od razu przy
  starcie (config jest walidowany przed liczeniem).
- **Nazwy metod muszą być unikalne.** Dwa bloki `ib_pruning` z tym samym `pi` wymagają
  różnych `name`.
- **`rf_sklearn`** nie dodaje się przez `[[methods]]`, tylko przez
  `sklearn_soft_voting = true`. Wtedy wyniki mają kolumny `agree_rf` i `speedup_vs_rf`.
- **`save_proba = true`** (klasyfikacja) zapisuje dla obu scenariuszy rozkład głosów drzew,
  które metoda odpytała (`y_proba`, `proba_classes`; dla `rf_sklearn`:
  `rf.predict_proba`). Służy tylko metrykom probabilistycznym (np. average
  precision; `analysis2` ich nie liczy) i jest liczony z głosów ostatniego mierzonego wywołania, poza pomiarem
  czasu ([[measure#ForestMethods.run]]), więc obejmuje te same drzewa co zapisane predykcje, także
  przy losowej kolejności, i nie wymaga drugiego przebiegu. Plik wyników rośnie
  kilkukrotnie; `false` to wyłącza.
- **Warianty lasu.** Wartość klucza lasu (`n_trees`, `max_depth`, `class_weight`, `model`,
  `bag_max_features`) może być
  listą, w `[forest]` albo w `[forest.per_dataset.<zbiór>]`: wtedy na każdym podziale
  (seed, fold) trenuje się osobny las dla każdej wartości, z tym samym seedem
  ([[config#forest_variants]]). Wartość jest kolumną przebiegu, więc wiersze wariantów się nie
  zastępują, a porównanie jest w parach. Przykład: `class_weight = ["none", "balanced"]` na
  zbiorach niezrównoważonych — `analysis2` traktuje każdy las jako osobną komórkę
  (zbiór, `class_weight`) ([[binary_analysis#Jednostki i oznaczenia]]). `class_weight` działa jak
  w `RandomForestClassifier` (`"balanced"`: wagi odwrotnie proporcjonalne do częstości klas);
  `"none"` zapisuje się jako pusta wartość, tak jak w plikach sprzed tej kolumny.
- **Zespoły inne niż las (`model`).** `"rf"` (domyślnie) to las losowy. Pozostałe wartości
  to sklearn `BaggingClassifier` z `n_trees` członkami, z których każdy jest potokiem
  `StandardScaler` + model bazowy ([[data#base_estimator]]): `"bagging_lr"` —
  `LogisticRegression(max_iter=1000)`, `"bagging_linsvc"` — `LinearSVC()`,
  `"bagging_mlp<N>[x<M>...]"` — `MLPClassifier` z warstwami ukrytymi `(N, M, ...)`
  (np. `"bagging_mlp16x8"`, `max_iter=500`). Każdy członek uczy się na próbce bootstrapowej
  i losowym udziale `bag_max_features` cech (domyślnie 0.7; przy `1.0` członkowie zgadzają
  się na ~95% próbek i wczesne zatrzymanie nie ma czego pokazać). Tylko klasyfikacja,
  tylko głosowanie twarde (bez liści nie ma `voting = "soft"` ani `rf_sklearn`, więc
  `sklearn_soft_voting = false`) i `max_depth = "none"` — inaczej `load_config` zgłasza
  błąd. `class_weight = "balanced"` działa dla `bagging_lr` i `bagging_linsvc`: wagi dostaje
  model bazowy, a każdy członek liczy je ze swojej próbki bootstrapowej (odpowiednik
  `"balanced_subsample"` lasu, którego tu nie ma). `MLPClassifier` nie ma wag klas, więc
  `bagging_mlp*` z `class_weight` innym niż `"none"` to błąd configu; przy liście modeli
  z siecią wagi ustawia się w `[forest.per_dataset.<zbiór>]` z listą samych modeli
  liniowych. W pliku wyników `"rf"` i `bag_max_features` lasu losowego
  zapisują się jako puste wartości, tak jak w plikach sprzed tych kolumn. Lista modeli
  (np. `model = ["rf", "bagging_lr"]`) to warianty na tym samym podziale; kombinacje różniące
  się tylko `bag_max_features` przy `"rf"` dają jeden las. Przykład:
  `configs/check/bagging.toml`.
- **Nowy parametr**: dopisz go do `config.toml` **i** jako pole `Config` (z walidacją
  w `load_config`) w `benchmark/config.py`.

## Podział danych: `seeds` i `folds`

Seed ustala podział danych i las (`random_state`); kolejne seedy to niezależne powtórzenia.

- **`folds = K >= 2`** (walidacja krzyżowa): na każdy seed `K` przebiegów (kolumna `fold`
  = 0..K−1). W klasyfikacji `StratifiedKFold`, w regresji `KFold`, oba z
  `shuffle=True, random_state=seed`. Każda próbka jest w teście **dokładnie raz** na seed,
  więc testy na poziomie próbek (McNemar, test gwarancji `pi`) liczy się na całym zbiorze
  bez powtórzeń. Udział testu to `1/K`, `test_size` jest ignorowane.
  Domyślnie `seeds = [1, 2]`, `folds = 5` — 10 lasów na zbiór, każdy na 80% danych;
  w `configs/agreement/`: `seeds = [1, 2, 3, 4, 5]` — 25 lasów (uzasadnienie:
  [[Decyzje projektowe#Cele: zgodność i czas]]).
- **`folds = 0`**: jeden losowy podział train/test na seed (`test_size`), w klasyfikacji
  stratyfikowany. Szybciej, ale zbiory testowe kolejnych seedów się nakładają (przy
  `test_size = 0.3` próbka jest średnio w 30% z nich). Tak liczą się szybkie sprawdzenia
  `configs/check/` (`fold = 0`).

Stratyfikacja wymaga co najmniej `max(folds, 2)` próbek każdej klasy; zbiór, który tego
nie spełnia, jest dzielony bez stratyfikacji (kolumna `stratified` w wynikach). Indeksy
próbek testowych (wiersze zbioru) zapisują się w kolumnie `test_idx`
([[Formaty danych#Plik wyników]]), w kolejności `y_true`: scenariusz online bierze
pierwsze `n_online` z nich, dlatego `test_idx` jest permutowane (`KFold` zwraca indeksy
posortowane).

[[config#load_config]] sprawdza: `folds` to 0 albo liczba całkowita >= 2, udział testu w (0, 1),
`val_size < 1 − udział testu`.

## Zbiór walidacyjny

`calib = "val"` (w `hyper`, `own`, `margin`, `margin_pi`, `margin_wc`, `softmax`, [[Opcje wspólne#calib]]) potrzebuje
`val_size > 0`; bez tego metoda jest pomijana z komunikatem.

- `val_size` to część **całego** zbioru odkładana z danych uczących **przed** treningiem
  lasu (w klasyfikacji stratyfikowana). Przy `folds = 5` i `val_size = 0.1` las metod
  `_val` uczy się na 70% danych (przy `folds = 0`, `test_size = 0.3`: na 60%). Zbiór
  testowy się nie zmienia.
- `val_forest = "separate"` (domyślnie): dwa lasy na przebieg. Metody OOB i bez kalibracji
  dostają las uczony na całej części uczącej (80% przy `folds = 5`,
  `train_set = "train"`), metody z `calib = "val"` las bez zbioru walidacyjnego (70%,
  `train_set = "train_no_val"`). Las `train` jest ten sam co przy `val_size = 0` (ten sam
  podział i seed), więc warianty z configu ablacyjnego porównuje się z metodami z `main`
  na tych samych lasach.
  Obie strategie mają ten sam budżet danych, więc koszt odłożenia danych jest częścią
  porównania. `full_voting` i `rf_sklearn` liczą się na obu lasach, więc `agree_full`
  zawsze dotyczy lasu metody. Bez metod `_val` drugi las nie powstaje.
- `val_forest = "shared"`: jeden las bez zbioru walidacyjnego dla wszystkich metod —
  porównanie samych kalibracji.
- `own_reg` zawsze używa danych OOB.

## Gotowe konfiguracje

| Plik | Co zawiera |
|---|---|
| `config.toml` | domyślny: `full_voting`, `IB_pi98`, `HYPER_pi98`, `GLEE_pi98_rand`, `MARGIN_k0`, `MARGINPI_pi98`, `MARGINWC_pi98`, `OWN_lam0.5_pi98`, `OWN_lam0.5_pi98_glee` na binarnych zbiorach syntetycznych (501 drzew, głębokość 5, bez limitu dla `binary_multi_features`, 2 seedy × 5 foldów, `n_repeats = 4`, bez `rf_sklearn` i bez zbioru walidacyjnego) + wyłączone warianty (`enabled = false`) i bloki regresyjne |
| `configs/agreement/<zadanie>/all.toml` (binary, multiclass, regression) | **cel zgodności**, wyniki do wniosków o zgodności, liczbie drzew i jakości: wszystkie zbiory zadania (syntetyczne i rzeczywiste z UCI, [[Zbiory danych]]), 5 × 5 walidacja krzyżowa, tylko `batch`, `n_repeats = 1`, `rf_sklearn`, `save_proba = false`, w binarnej `val_size = 0.1` (warianty `_val`). Metody: siatka „jeden czynnik naraz” — każda rodzina w wariancie domyślnym dla `pi` 0,95 i 0,98 (tylko te dwa poziomy; MARGIN: `k` −1 / 0 / 1 / 2) i każda niedomyślna wartość każdej opcji osobno przy `pi = 0.98` (binarne); w wieloklasowym zamiast niej wybrany zestaw pięciu metod (25 bloków + `rf_sklearn`): `pi` 0,95 / 0,98, IB z `multiclass` 2 / 3 / 4, HYPER i OWN (`lam` 0,25 / 0,5 / 0,75) z `multiclass = 2`, GLEE, MARGIN i MARGIN_WC `rule = "normal"` dla `k` −1 / 0 / 1 / 2, wszystko w kolejności `fixed`, bez zbioru walidacyjnego ([[Decyzje projektowe#Cele: zgodność i czas]]); w regresji mała pełna siatka (17 bloków + `rf_sklearn`): `pi` 0,95 / 0,98 × `delta_std` 0,05 / 0,1, dla `own_reg` także × `t_oob` 5 / 20 / 50, reszta opcji domyślna. Warianty lasu `class_weight = ["none", "balanced"]`: `imbalanced`, `rare_event`, `multi_rare_class`. Pliki `data/results/agreement/<zadanie>.parquet` |
| `configs/agreement/regression/t51.toml` | **cel zgodności**, regresja na małych lasach: kopia `configs/agreement/regression/all.toml` (te same zbiory, 5 × 5 walidacja krzyżowa i 17 bloków metod) z lasami po 51 drzew zamiast 501, głębokość 5. Ok. 2 h (1 seed ok. 25 min, głównie uczenie lasów). Plik `data/results/agreement/regression_t51.parquet`; analiza: `RESULTS` i `TREES = 51` w `analysis2/regression_analysis/data.py` |
| `configs/agreement/<zadanie>/bagging.toml` i `mlp.toml` (binary, multiclass) | **cel zgodności dla zespołów innych niż las**: `bagging.toml` ma `model = ["bagging_lr", "bagging_linsvc"]`, `mlp.toml` ma `model = "bagging_mlp16"`; poza tym oba pliki są takie same. 501 członków, `bag_max_features = 0.7`, `max_depth = "none"`. Zbiory, seedy (5) i foldy (5) jak w `all.toml` i **ten sam `out_file`**, więc bagging to kolejne komórki (warianty lasu) obok lasu losowego w `analysis2`; nie uruchamiać równolegle z `all.toml` ani ze sobą nawzajem. `val_size = 0` (tylko kalibracja out-of-bag, jeden zespół na przebieg), bez `rf_sklearn` i wariantów `voting = "soft"`, bez `class_weight` per zbiór (sieć nie ma wag klas). 23 bloki: `full_voting`, warianty z `analysis2` (IB, HYPER ± `prior_balance`, OWN `lam` 0,25 / 0,5 / 0,75, `GLEE_pi98`, MARGIN `k` −1 … 2, `MARGINWC_k2_norm`) i podstawowe warianty przy `pi` 0,95 / 0,98 (`GLEE_rand`, `OWN_glee`, MARGIN_PI, MARGIN_WC, SOFTMAX); w wieloklasowym IB / HYPER / OWN jako `_top2`. Koszt: `bagging.toml` — trening to sekundy, czas zajmują predykcje metod; `mlp.toml` — głównie trening sieci, ok. 1–1,5 min i więcej na zespół 501 sieci z `early_stopping` (16 rdzeni), czyli rząd doby na zadanie |
| `configs/agreement/binary/extra.toml` | **warianty spoza `binary/all.toml`**: `MARGINWC_k1_norm`, `MARGINWC_k0_norm`, `MARGINWC_k-1_norm` i `OWN_lam0.9_pi98`, dopisywane do przebiegów `binary/all.toml` (ten sam `out_file`, `[benchmark]` i `[forest]` bez zmian, `skip_existing = true`). Lasy uczą się od nowa: 525, ok. 5,5 h. Nie uruchamiać równolegle z innym configiem o tym samym `out_file` |
| `configs/agreement/binary/margins.toml` | **marginesy głosowania** dla przebiegów `binary/all.toml`: te same zbiory, seedy, foldy i lasy (sekcje `[benchmark]` i `[forest]` bez zmian, poza `out_file` i `save_proba = true`), tylko `full_voting` i `rf_sklearn` (+ `MARGIN_k0_val`, żeby powstał las `train_no_val`). `y_proba` pełnego lasu daje margines każdej próbki testowej, do zgodności w przedziałach marginesu. Łączenie z `binary.parquet` po (`dataset`, `seed`, `fold`, `class_weight`, `train_set`) i `test_idx`. Plik `data/results/agreement/binary_margins.parquet` |
| `configs/time/binary/real.toml` | **cel czasu**, klasyfikacja binarna: 11 rzeczywistych zbiorów z UCI, 1 seed × 5 foldów, `batch` i `online` (`n_online = 500`), `n_repeats = 5`, `rf_sklearn`, bez zbioru walidacyjnego, lasy jak w celu zgodności (501 drzew, głębokość 5). 17 bloków przy `pi = 0.98`, kolejność `fixed`: `full_voting`, `IB_pi98`, `HYPER_pi98`, `HYPER_pi98_bal`, `OWN_lam{0.25,0.5,0.75}_pi98`, `GLEE_pi98`, `MARGIN_k{-1,0,1,2}`, `MARGINWC_k{-1,0,1,2}_norm`, `SOFTMAX_pi98`. Uruchamiać w jednej sesji, bez `--resume`. Plik `data/results/time/binary_real.parquet`. |
| `configs/time/binary/bagging.toml` i `mlp.toml` | **cel czasu**, zespoły inne niż las: te same zbiory, protokół i 17 bloków co `configs/time/binary/real.toml`, ale `model = ["bagging_lr", "bagging_linsvc"]` (`bagging.toml`) albo `model = "bagging_mlp16"` (`mlp.toml`, trening sieci to 1,5–3 h sesji) (501 członków, `bag_max_features = 0.7`, `max_depth = "none"`), bez `rf_sklearn`. Osobny plik, bo las ma `max_depth = 5`. `speedup_vs_full` porównuje modele niezależnie od sesji; czasy bezwzględne (µs na próbkę) lasu i baggingu tylko z jednej sesji, więc przy porównaniu modeli uruchamiać `real.toml`, `bagging.toml` i `mlp.toml` jeden po drugim. Pliki `data/results/time/binary_bagging.parquet` i `binary_mlp.parquet` |
| `configs/time/multiclass/all.toml` | **cel czasu**, klasyfikacja wieloklasowa: te same zbiory (9 syntetycznych i 8 rzeczywistych), lasy i 25 bloków metod co w `configs/agreement/multiclass/all.toml` (bez drugiego lasu `class_weight = "balanced"` na `multi_rare_class`), 1 seed × 5 foldów, `batch` i `online` (`n_online = 500`), `n_repeats = 5`, `rf_sklearn`. Uruchamiać w jednej sesji, bez `--resume`. Plik `data/results/time/multiclass.parquet` |
| `configs/time/regression/all.toml` | **cel czasu**, regresja: te same zbiory (6 syntetycznych i 10 rzeczywistych), lasy i 17 bloków metod co w `configs/agreement/regression/all.toml`, 1 seed × 5 foldów, `batch` i `online` (`n_online = 500`), `n_repeats = 5`, `rf_sklearn`. Uruchamiać w jednej sesji, bez `--resume`. Plik `data/results/time/regression.parquet` |
| `configs/check/<zadanie>.toml` | szybkie sprawdzenie po zmianach w kodzie: jeden zbiór `generated/sanity/*_check`, jeden seed, `folds = 0`, podstawowe metody, oba scenariusze; wyniki w `data/results/check/` |
| `configs/check/regression_t51.toml` | mały przykład regresji: `generated/sanity/reg_small` (1000 próbek), las 51 drzew bez limitu głębokości, jeden seed, `folds = 0`, oba scenariusze; GLEEREG dla `delta_std` 0,01 / 0,05 / 0,1 i OWNREG dla `t_oob` 5 / 10 / 20 / 50 oraz `t_min = 10` (przy `pi = 0.95`); wyniki w `data/results/check/regression_t51.parquet` |
| `configs/check/bagging.toml` | szybkie sprawdzenie zespołów innych niż las: `binary_small` i `imbalanced`, `model = ["bagging_lr", "bagging_linsvc", "bagging_mlp16"]` po 51 członków, `bag_max_features = 0.7`, na `imbalanced` modele liniowe z `class_weight = ["none", "balanced"]`, bez `rf_sklearn`, metody z głosowaniem twardym (IB przy `pi = 0.95`, bo dla T = 51 jest tylko ta tablica); wyniki w `data/results/check/bagging.parquet` |

**Dlaczego dwa cele.** Zgodność i liczba drzew nie zależą od powtórzeń pomiaru ani od
obciążenia komputera, a czas — tak. Wcześniejsze configi (`main`, `ablation`, `params`)
mierzyły czas wszędzie (`n_repeats` 3–4, oba scenariusze), także tam, gdzie pytaniem była
tylko zgodność, i za to płaciły 3–4× czasu liczenia. Cel zgodności liczy każdą metodę raz,
więc może objąć wszystkie warianty, a trzy zadania mogą liczyć się równolegle (osobne
`out_file`). Pomiar czasu (jedna sesja, powtórzenia, `online`) dostanie osobne configi.

**Testy przy wielu metodach.** Testy między metodami mają jednostkę „zbiór”, a ich moc
zależy od liczby zbiorów N i liczby porównań: przy k − 1 porównaniach z kontrolą Holm wymaga
p < 0,05/(k − 1), a dokładny Wilcoxon daje najmniejsze p = 2/2ᴺ. Przy 65 porównaniach
(binarne, N = 19) próg to 7,7·10⁻⁴ wobec najmniejszego p 3,8·10⁻⁶ — test może odrzucić H0,
ale moc jest mniejsza niż przy jednej metodzie z rodziny. Dlatego `analysis2` porównuje tylko
warianty wybrane w `METHODS` swojego `data.py`. Starsze pliki wyników
(`*_main.parquet`, `*_full.parquet`, `*_params.parquet`) dalej się wczytują.

Zobacz też: [[config]] (kod), [[methods]] (bloki `[[methods]]` → obiekty, przez [[registry#build_method]]).
