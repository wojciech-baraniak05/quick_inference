---
tags: [konfiguracja]
aliases: [config.toml, Ustawienia]
---

# Konfiguracja (`config.toml`)

Wszystkie parametry badania są w `config.toml` w katalogu głównym — w kodzie nie trzeba
niczego zmieniać. Inny plik podaje się argumentem albo zmienną `QI_CONFIG`
(też dla komórek `# %%`; ścieżka względna jest szukana najpierw w bieżącym katalogu,
potem w katalogu głównym repozytorium):

```powershell
cd src
python testing.py ../configs/classification_all.toml
```

Plik czyta [[config]] (`src/config.py`) i wystawia wartości jako stałe modułu
(`from config import SEED, MODES, METHODS`).

## Przykład z komentarzami

```toml
seed = 1                              # tylko dla generate_datasets.py

[benchmark]
task = "classification"               # albo "regression": las regresyjny i metody *_reg
datasets = ["generated/binary"]       # foldery (wszystkie *.parquet) lub pliki, względem data/
out_file = "results/binary.parquet"   # względem data/; wszystkie przebiegi w jednym pliku
drop_columns = ["year", "CO"]         # kolumny zbiorów, które nie są cechami
modes    = ["batch", "online"]
seeds    = [1, 2, 3]                  # seed = podział train/test ORAZ las
test_size = 0.3
val_size  = 0.0                       # > 0: zbiór walidacyjny dla calib = "val" (część całego zbioru)
val_forest = "separate"               # albo "shared" (rozdz. Zbiór walidacyjny)
n_online  = 500                       # pierwsze n_online próbek X_test w trybie online
n_repeats = 1                         # pomiar czasu: mediana z n_repeats uruchomień
sklearn_soft_voting = true            # czy dodać rf_sklearn (i kolumny *_rf)
save_proba = true                     # rozkład głosów do metryk probabilistycznych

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
| `[benchmark]` | `task` (domyślnie `classification`), `datasets`, `drop_columns` (domyślnie pusta lista), `out_file`, `modes`, `seeds`, `test_size`, `val_size` (domyślnie 0), `val_forest`, `n_online`, `n_repeats`, `sklearn_soft_voting`, `save_proba` (domyślnie `true`) |
| `[forest]` | `n_trees`, `max_depth` |
| `[forest.per_dataset.<zbiór>]` | opcjonalne nadpisanie `n_trees` i/lub `max_depth` dla jednego zbioru |
| `[[methods]]` | `type`, opcjonalnie `name` i `enabled`, reszta to parametry konstruktora metody |

Brak klucza w pliku daje `KeyError` przy imporcie `config.py`, poza wymienionymi wyżej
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
  w [[report]]) i jest liczony w osobnym przebiegu po pomiarze czasu, więc `time_s`
  obejmuje tylko predykcje twarde. W `online` drugi przebieg odtwarza pierwszy próbka po
  próbce (z odtworzonym generatorem losowym), więc obejmuje te same drzewa. Plik wyników
  rośnie kilkukrotnie; `false` to wyłącza.
- **Nowy parametr**: dopisz go do `config.toml` **i** wystaw jako stałą w `src/config.py`.

## Zbiór walidacyjny

`calib = "val"` (w `hyper`, `own`, `margin`, `margin_pi`, `margin_wc`, [[Opcje wspólne#calib]]) potrzebuje
`val_size > 0`; bez tego metoda jest pomijana z komunikatem.

- `val_size` to część **całego** zbioru odkładana z danych uczących **przed** treningiem
  lasu. Przy `test_size = 0.3` i `val_size = 0.1` las metod `_val` uczy się na 60% danych.
  Zbiór testowy się nie zmienia.
- `val_forest = "separate"` (domyślnie): dwa lasy na seed. Metody OOB i bez kalibracji
  dostają las uczony na całej części uczącej (70%, `forest_data = "train"`), metody
  z `calib = "val"` las bez zbioru walidacyjnego (60%, `forest_data = "train_no_val"`).
  Obie strategie mają ten sam budżet danych, więc koszt odłożenia danych jest częścią
  porównania. `full_voting` i `rf_sklearn` liczą się na obu lasach, więc `agree_full`
  zawsze dotyczy lasu metody. Bez metod `_val` drugi las nie powstaje.
- `val_forest = "shared"`: jeden las bez zbioru walidacyjnego dla wszystkich metod —
  porównanie samych kalibracji.
- `own_reg` zawsze używa danych OOB.

## Gotowe konfiguracje

| Plik | Co zawiera |
|---|---|
| `config.toml` | domyślny: `full_voting`, `IB_pi98`, `HYPER_pi98`, `GLEE_pi98_rand`, `MARGIN_k0`, `MARGINPI_pi98`, `MARGINWC_pi98`, `OWN_lam0.5_pi98`, `OWN_lam0.5_pi98_glee` na binarnych zbiorach syntetycznych (501 drzew, głębokość 5, bez limitu dla `binary_multi_features`, seedy 1–10, `n_repeats = 4`, bez `rf_sklearn` i bez zbioru walidacyjnego) + wyłączone warianty (`enabled = false`) i bloki regresyjne |
| `configs/classification_all.toml` | pełny przebieg klasyfikacji: wszystkie metody i warianty (IB full / pair / random, HYPER full / pair / val, GLEE, MARGIN oob / val, MARGINPI oob / val, MARGINWC oob / val / normal, OWN zwykły / GLEE / pair) na wszystkich binarnych i wieloklasowych zbiorach syntetycznych, jeden seed (`seeds = [1]`), `val_size = 0.1`, `rf_sklearn`, drzewa bez limitu głębokości dla dwóch zbiorów `*_multi_features`. Warianty `full` są pomijane dla zbiorów z 4+ klasami; pokrywają je warianty `_pair` |
| `configs/classification_quick.toml` | te same metody co `classification_all.toml`, ale tylko trzy zbiory (`binary_check`, `multi_check`, `multi_many_classes`) i pięć seedów; wyniki w osobnym pliku |
| `configs/binary_config_full.toml`, `configs/multiclass_config_full.toml` | pełny przebieg jednej grupy zbiorów: 10 seedów, `val_size = 0.1`, `rf_sklearn`, warianty kolejności (`shuffled`, `random`), `_val`, `_mass`, `_bal`, GLEE `fixed` / `_cp`, OWN `_glee_cp`; w binarnym także MARGINPI i MARGINWC, w wieloklasowym warianty `_pair` |
| `configs/regression_config_full.toml` | regresja: `ib_reg`, `glee_reg`, `own_reg` dla `pi` 0,95 / 0,98 / 0,99, kalibracja `_ncal` / `_nocal`, kolejność `random`, `own_reg` z `nu0 = 5`; 10 seedów |
| `configs/*_config_simple.toml` (binary, multiclass, regression) | szybkie sprawdzenie: jeden zbiór `*_check`, jeden seed, podstawowe metody |

Zobacz też: [[config]] (kod), [[registry]] (bloki `[[methods]]` → obiekty).
