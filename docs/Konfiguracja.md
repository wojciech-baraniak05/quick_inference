---
tags: [konfiguracja]
aliases: [config.toml, Ustawienia]
---

# Konfiguracja (`config.toml`)

Wszystkie parametry badania są w `config.toml` w katalogu głównym — w kodzie nie trzeba
niczego zmieniać. Inny plik podaje się argumentem (ścieżka względna jest szukana najpierw
w bieżącym katalogu, potem w katalogu głównym repozytorium):

```powershell
python -m benchmark configs/binary_config_main.toml
```

Z `--resume` (albo `skip_existing = true` w `[benchmark]`) metody, których wiersze
z tymi samymi ustawieniami przebiegu już są w `out_file`, nie są liczone ponownie, a las,
dla którego nic nie zostało, nie jest nawet trenowany — po dopisaniu jednej metody do
configu liczy się tylko ona:

```powershell
python -m benchmark configs/binary_config_main.toml --resume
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

[forest.per_dataset.binary_multi_features]   # nadpisanie dla jednego zbioru (nazwa pliku bez .parquet)
max_depth = "none"                    # klucze n_trees / max_depth; brak → wartość z [forest]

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
type = "ib_reg"
pi = 0.98
delta_std = 0.05
```

Parametry każdej metody: notatki w [[Przegląd metod]].

## Sekcje i klucze

| Sekcja | Klucze |
|---|---|
| poziom główny | `seed`: ziarno generowania zbiorów syntetycznych |
| `[benchmark]` | `task` (domyślnie `classification`), `datasets`, `drop_columns` (domyślnie pusta lista), `out_file`, `modes`, `seeds`, `folds` (domyślnie 0), `test_size` (wymagany tylko przy `folds = 0`), `val_size` (domyślnie 0), `val_forest`, `n_online`, `n_repeats`, `sklearn_soft_voting`, `save_proba` (domyślnie `true`), `skip_existing` (domyślnie `false`) |
| `[forest]` | `n_trees`, `max_depth` |
| `[forest.per_dataset.<zbiór>]` | opcjonalne nadpisanie `n_trees` i/lub `max_depth` dla jednego zbioru |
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
  `rf.predict_proba`). Służy tylko metrykom probabilistycznym (average precision
  w [[report]]) i jest liczony z głosów ostatniego mierzonego wywołania, poza pomiarem
  czasu ([[measure#ForestMethods.run]]), więc obejmuje te same drzewa co zapisane predykcje, także
  przy losowej kolejności, i nie wymaga drugiego przebiegu. Plik wyników rośnie
  kilkukrotnie; `false` to wyłącza.
- **Nowy parametr**: dopisz go do `config.toml` **i** jako pole `Config` (z walidacją
  w `load_config`) w `benchmark/config.py`.

## Podział danych: `seeds` i `folds`

Seed ustala podział danych i las (`random_state`); kolejne seedy to niezależne powtórzenia.

- **`folds = K >= 2`** (walidacja krzyżowa): na każdy seed `K` przebiegów (kolumna `fold`
  = 0..K−1). W klasyfikacji `StratifiedKFold`, w regresji `KFold`, oba z
  `shuffle=True, random_state=seed`. Każda próbka jest w teście **dokładnie raz** na seed,
  więc testy na poziomie próbek (McNemar, test gwarancji `pi`) liczy się na całym zbiorze
  bez powtórzeń ([[stat_tests]]). Udział testu to `1/K`, `test_size` jest ignorowane.
  Domyślnie i w `configs/*_config_main.toml`: `seeds = [1, 2]`, `folds = 5` — 10 lasów
  na zbiór, każdy na 80% danych.
- **`folds = 0`**: jeden losowy podział train/test na seed (`test_size`), w klasyfikacji
  stratyfikowany. Szybciej, ale zbiory testowe kolejnych seedów się nakładają (przy
  `test_size = 0.3` próbka jest średnio w 30% z nich). Tak liczą się configi `simple`
  i `params` (`fold = 0`).

Stratyfikacja wymaga co najmniej `max(folds, 2)` próbek każdej klasy; zbiór, który tego
nie spełnia, jest dzielony bez stratyfikacji (kolumna `stratified` w wynikach). Indeksy
próbek testowych (wiersze zbioru) zapisują się w kolumnie `test_idx`
([[Formaty danych#Plik wyników]]), w kolejności `y_true`: scenariusz online bierze
pierwsze `n_online` z nich, dlatego `test_idx` jest permutowane (`KFold` zwraca indeksy
posortowane).

[[config#load_config]] sprawdza: `folds` to 0 albo liczba całkowita >= 2, udział testu w (0, 1),
`val_size < 1 − udział testu`.

## Zbiór walidacyjny

`calib = "val"` (w `hyper`, `own`, `margin`, `margin_pi`, `margin_wc`, [[Opcje wspólne#calib]]) potrzebuje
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
| `configs/*_config_main.toml` (binary, multiclass, regression) | **główne porównanie** do wniosków: wszystkie zbiory zadania (syntetyczne i rzeczywiste z UCI, [[Zbiory danych]]), 2 × 5 walidacja krzyżowa, `rf_sklearn`, `val_size = 0`, po jednej metodzie z rodziny + odniesienie (kontrola testów, [[report]]). Binarne: `IB_pi98`, `HYPER_pi98`, `GLEE_pi98_rand`, `MARGIN_k0`, `MARGINPI_pi98`, `MARGINWC_pi98`, `OWN_lam0.5_pi98`, `OWN_lam0.5_pi98_glee`; wieloklasowe: to samo z IB / HYPER / OWN w wariancie `_top2` (działa przy każdej liczbie klas); regresja: `IBREG_pi98_ds0.05`, `GLEEREG_pi98_ds0.05`, `OWNREG_nuEB_pi98_ds0.05` |
| `configs/*_config_ablation.toml` (binary, multiclass, regression) | **ablacja**: te same zbiory, seedy i foldy co `main`, warianty metod razem z wariantem bazowym rodziny: kolejność (`_shuf`, `_rand`), `_val` (`val_size = 0.1`), `_mass`, `_bal`, GLEE `fixed` / `_cp` / `_soft`, OWN `_glee_cp`, `MARGINWC_k2_norm`, w wieloklasowym „full” / `_top3`, w regresji `_ncal` / `_nocal`, `nu5`; poziomy `pi` 0,95 / 0,98 / 0,99 (krzywa koszt – zgodność, test gwarancji przy kilku `pi`) |
| `configs/*_config_simple.toml` (binary, multiclass, regression) | szybkie sprawdzenie po zmianach w kodzie: jeden zbiór `generated/sanity/*_check`, jeden seed, `folds = 0`, podstawowe metody |
| `configs/*_config_params.toml` (binary, multiclass, regression) | badanie wpływu parametrów metod na decyzje (`agree_full`, `trees_frac`) i czasy: `sanity/*_check` + dwa zbiory (w wieloklasowym trzy), `folds = 0`, `pi = 0.98` wszędzie, jeden parametr zmieniony na wariant (`n_prior`, `smooth`, `_mass`, `_bal`, `_val`, `min_votes`, `_cp`, `fpc`, `_soft`, `lam`, `glee`, `k`, `ranking`, `delta_std`, `calibrate`, `t_min`, `nu0`), każdy w kolejnościach fixed / `_shuf` / `_rand`; 3 seedy, `n_repeats = 3`, bez `rf_sklearn`; każdy liczy się do 30 min |

Dlaczego jedna metoda z rodziny w `main`: testy między metodami mają jednostkę „zbiór”,
a ich moc zależy od liczby zbiorów N i liczby porównań. Przy 8 porównaniach z kontrolą
Holm wymaga p < 0,05/8; dokładny Wilcoxon daje najmniejsze p = 2/2ᴺ, więc potrzeba
N >= 9 zbiorów ([[Decyzje projektowe]]). Pełne pliki `*_config_full.toml` (10 seedów,
wszystkie warianty, 10 zbiorów) zastąpiły `main` i `ablation`; ich wyniki
(`*_full.parquet`) dalej się wczytują (`fold = 0`).

Zobacz też: [[config]] (kod), [[methods]] (bloki `[[methods]]` → obiekty, przez [[registry#build_method]]).
