---
tags: [moduł, konfiguracja]
źródło: benchmark/config.py
aliases: [config.py]
---

# config — `benchmark/config.py`

Wczytuje i sprawdza plik ustawień (`config.toml` albo `configs/*.toml`) do obiektu
[[#Config]]. Nic nie dzieje się przy imporcie: plik czyta dopiero [[#load_config]], więc
kilka configów można wczytać w jednym procesie (tak robią testy). Do 2026-12-02 był to
moduł stałych `src/config.py` wczytywany przy imporcie, z plikiem wskazywanym zmienną
`QI_CONFIG`.

Używają go: [[run]], [[generate]]
i [[download]] (sam `seed`, [[#config_seed]]).

## Config

Zamrożona `dataclass` z polami:

| Pole | Źródło w TOML | Uwagi |
|---|---|---|
| `path` | — | ścieżka bezwzględna wczytanego pliku |
| `seed` | `seed` | seed zbiorów syntetycznych |
| `task` | `[benchmark] task` | domyślnie `"classification"`; inne niż `TASKS` ([[data]]) → błąd ([[params#check_choice]]) |
| `datasets` | `datasets` | ścieżki względem `data/` |
| `drop_columns` | `drop_columns` | kolumny niebędące cechami |
| `out_file` | `out_file` | stary klucz `out_dir` → `ValueError` z podpowiedzią |
| `modes` | `modes` | sprawdzane przez [[modes#check_modes]] |
| `seeds` | `seeds` | seed = powtórzenie (podział danych i las) |
| `folds` | `folds` (domyślnie `0`) | przez [[#_folds]]; `K >= 2` = K-fold na seed ([[Konfiguracja#Podział danych: seeds i folds]]) |
| `test_size` | `test_size` | **faktyczny** udział testu: `1 / folds` przy walidacji krzyżowej (klucz `test_size` jest wtedy ignorowany i niewymagany), inaczej `test_size`; musi być w (0, 1) |
| `val_size` | `val_size` (domyślnie `0`) | część całego zbioru na zbiór walidacyjny; musi być w [0, 1 − `test_size`) |
| `val_forest` | `val_forest` | `"separate"` / `"shared"`, inne → błąd ([[params#check_choice]]) |
| `n_online`, `n_repeats` | `n_online`, `n_repeats` | |
| `sklearn_soft_voting` | `sklearn_soft_voting` | włącza `rf_sklearn` |
| `save_proba` | `save_proba` (domyślnie `true`) | zapis rozkładu głosów (`y_proba`) w klasyfikacji, scenariusze `batch` i `online`; tylko do metryk, liczony poza pomiarem czasu |
| `skip_existing` | `skip_existing` (domyślnie `false`) | to samo co `--resume`: metody, których wiersze z tymi samymi ustawieniami przebiegu już są w `out_file`, nie są liczone ponownie ([[storage#StoredRuns]]) |
| `n_trees`, `max_depth`, `class_weight` | `[forest]` | przez [[#_n_trees]], [[#_max_depth]] i [[#_class_weight]]; zawsze **krotka** wartości: skalar z TOML → jedna, lista → warianty ([[#_forest_values]]); `class_weight` domyślnie `"none"` (`None`), w regresji wartość inna niż `None` (także w `per_dataset`) → błąd |
| `model`, `bag_max_features` | `[forest]` | przez [[#_model]] i [[#_bag_max_features]], krotki jak wyżej; `model` domyślnie `"rf"` (`None`, las losowy), `bag_max_features` domyślnie `0.7` (`data.BAG_MAX_FEATURES`); ograniczenia baggingu sprawdza [[#_check_ensembles]] |
| `forest_per_dataset` | `[forest.per_dataset.*]` | tylko klucze z `FOREST_KEYS` (`n_trees`, `max_depth`, `class_weight`, `model`, `bag_max_features`), wartości jak wyżej (krotki); nieznany klucz → błąd |
| `methods` | `[[methods]]` | lista słowników przekazywana do [[methods#build_methods]] |

### name
Właściwość: `path` względem katalogu głównego (kolumna `config` pliku wyników), a dla pliku
spoza repozytorium ścieżka bezwzględna.

### forest_params
```python
def forest_params(dataset: str | None) -> dict[str, tuple]
```
Wartości parametrów lasu dla zbioru o nazwie pliku `dataset` (bez `.parquet`): klucze
`FOREST_KEYS` z `[forest]` nadpisane wpisami z `[forest.per_dataset.<dataset>]`, każda jako
krotka; `dataset = None` → same wartości z `[forest]`. [[run]] używa [[#forest_variants]].

### forest_variants
```python
def forest_variants(dataset: str | None) -> list[ForestSpec]
```
Lasy jednego podziału zbioru: każda kombinacja wartości z [[#forest_params]]
(`itertools.product`, w kolejności z configu), np. `class_weight = ["none", "balanced"]` →
dwa [[#ForestSpec]] różniące się `class_weight`. Bez wariantów — jeden. [[run]] trenuje każdy
wariant na tym samym podziale z tym samym seedem (porównanie w parach). Las losowy
(`model = None`) dostaje `bag_max_features = None`, a powtórzone w ten sposób kombinacje są
usuwane (np. `model = ["rf", "bagging_lr"]`, `bag_max_features = [0.5, 1.0]` → trzy lasy, nie
cztery).

### ForestSpec
Zamrożona `dataclass` jednego lasu: `n_trees: int`, `max_depth: int | None` (`None` = bez
limitu), `class_weight: str | None` (`None` = bez wag), `model: str | None` (`None` = las
losowy, inaczej np. `"bagging_lr"`), `bag_max_features: float | None` (`None` przy lesie
losowym). Do 2026-12-06 wariant lasu był
słownikiem `dict[str, Any]`, a pola `Config` miały typ „skalar albo lista”, więc każde
miejsce użycia sprawdzało `isinstance(v, list)` albo czytało `forest.get(...)`.

## Funkcje

### load_config
```python
def load_config(path=None) -> Config
```
Wczytuje plik ([[#config_path]]) i sprawdza wszystkie klucze; błąd → `ValueError`
z nazwą sekcji i klucza. Na końcu [[#_check_ensembles]] na gotowym `Config`.

### config_path
```python
def config_path(value=None) -> Path
```
Ustala, który plik TOML wczytać.
1. `None` → `ROOT / "config.toml"`.
2. Ścieżka względna, która nie istnieje względem bieżącego katalogu → próbuje względem
   `ROOT` (katalogu głównego repozytorium).
3. Plik nie istnieje → `FileNotFoundError`.
4. Zwraca ścieżkę bezwzględną (`resolve()`).

### config_seed
```python
def config_seed(path=None) -> int
```
Sam klucz `seed`, bez sprawdzania reszty pliku: skrypty zbiorów danych potrzebują tylko
jego.

### _n_trees
```python
def _n_trees(value, where: str) -> int
```
Walidacja `n_trees`: musi być `int` ≥ 1 (bool odrzucany, choć w Pythonie `bool` jest
podklasą `int`). `where` (np. `"[forest]"`) trafia do komunikatu błędu.

### _max_depth
```python
def _max_depth(value, where: str) -> int | None
```
Walidacja `max_depth`: dodatnia liczba całkowita albo napis `"none"` (bez wielkości liter)
→ `None`, czyli bez limitu głębokości. TOML nie ma `null`, stąd napis.

### _folds
```python
def _folds(value) -> int
```
Walidacja `folds`: `0` (jeden podział train/test na seed) albo liczba całkowita >= 2
(walidacja krzyżowa); bool, liczba niecałkowita, ujemna i `1` → `ValueError`.

### _class_weight
`"none"` → `None`, `"balanced"` / `"balanced_subsample"` bez zmian (jak w
`RandomForestClassifier`), inne → `ValueError` (`CLASS_WEIGHTS`, [[params#check_choice]]).
Przy baggingu dozwolone są tylko `"none"` i `"balanced"`, i to nie dla sieci: sprawdza to
[[#_check_ensembles]].

### _model
`"rf"` → `None`; inna wartość musi być nazwą zrozumiałą dla [[data#base_estimator]]
(`"bagging_lr"`, `"bagging_linsvc"`, `"bagging_mlp<N>[x<M>...]"`), inaczej `ValueError`
z nazwą sekcji. Jedna reguła nazw w jednym miejscu: config i trening lasu jej nie powielają.

### _bag_max_features
Liczba (nie bool) w (0, 1] → `float`, inaczej `ValueError`.

### _check_ensembles
Dla `[forest]` i każdej tabeli `per_dataset` przegląda [[#forest_variants]]: wariant
z `model` innym niż las losowy wymaga `task = "classification"` i `max_depth = "none"`,
a jego `class_weight` musi przyjąć [[data#base_estimator]]: `"none"` albo `"balanced"`, przy
`bagging_mlp*` tylko `"none"` (inaczej `ValueError` z sekcją). Sprawdza kombinacje, nie klucze
osobno, bo `max_depth = 5` przy `model = ["rf", "bagging_lr"]` albo `class_weight =
["none", "balanced"]` przy `model = ["bagging_lr", "bagging_mlp16"]` jest błędem tylko dla
jednego z lasów.

### _forest_values
Wartości klucza lasu jako krotka: skalar → jedna wartość przez parser klucza
(`FOREST_PARSERS`), lista → każdy element przez parser, lista niepusta i bez powtórzeń.

### _per_dataset
Walidacja tabel `[forest.per_dataset.<zbiór>]`: tylko klucze z `FOREST_KEYS`, wartości przez
[[#_forest_values]].
