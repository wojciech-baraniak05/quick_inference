---
tags: [moduł, konfiguracja]
źródło: src/config.py
aliases: [config.py]
---

# config — `src/config.py`

Wczytuje ustawienia z `config.toml` w katalogu głównym albo z pliku wskazanego zmienną
środowiskową `QI_CONFIG` (np. `configs/binary_config_main.toml`). Wszystko dzieje się
**przy imporcie modułu**: po `import config as cfg` stałe są gotowe i zwalidowane.

Używają go: [[testing]], [[summary#main]] (domyślny plik wyników),
[[generate_datasets]] (`SEED`).

## Funkcje

### _config_path
```python
def _config_path() -> Path
```
Ustala, który plik TOML wczytać.
1. Brak `QI_CONFIG` → `ROOT / "config.toml"`.
2. Ścieżka względna, która nie istnieje względem bieżącego katalogu → próbuje względem
   `ROOT` (katalogu głównego repozytorium).
3. Plik nie istnieje → `FileNotFoundError`.
4. Zwraca ścieżkę bezwzględną (`resolve()`).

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

### forest_params
```python
def forest_params(dataset: str) -> dict[str, Any]
```
Parametry lasu dla zbioru o nazwie pliku `dataset` (bez `.parquet`):
`{"n_trees": N_TREES, "max_depth": MAX_DEPTH}` nadpisane wpisami z
`[forest.per_dataset.<dataset>]`. Wywoływana w [[testing]] dla każdego zbioru.

## Kod na poziomie modułu (stałe)

| Stała | Źródło w TOML | Uwagi |
|---|---|---|
| `ROOT` | — | katalog główny repo (`src/..`) |
| `CONFIG_PATH` | — | wynik [[#_config_path]] |
| `SEED` | `seed` | seed zbiorów syntetycznych |
| `TASK` | `[benchmark] task` | domyślnie `"classification"` |
| `DATASETS` | `datasets` | ścieżki względem `data/` |
| `DROP_COLUMNS` | `drop_columns` | kolumny niebędące cechami |
| `OUT_FILE` | `out_file` | stary klucz `out_dir` → `ValueError` z podpowiedzią |
| `MODES`, `SEEDS` | `modes`, `seeds` | seed = powtórzenie (podział danych i las) |
| `FOLDS` | `folds` (domyślnie `0`) | przez [[#_folds]]; `K >= 2` = K-fold na seed ([[Konfiguracja#Podział danych: seeds i folds]]) |
| `TEST_SIZE` | `test_size` | **faktyczny** udział testu: `1 / FOLDS` przy walidacji krzyżowej (klucz `test_size` jest wtedy ignorowany i niewymagany), inaczej `test_size`; musi być w (0, 1) |
| `VAL_SIZE` | `val_size` (domyślnie `0`) | część całego zbioru na zbiór walidacyjny; musi być w [0, 1 − `TEST_SIZE`) |
| `VAL_FOREST` | `val_forest` | `"separate"` / `"shared"`, inne → błąd |
| `N_ONLINE`, `N_REPEATS` | `n_online`, `n_repeats` | |
| `SKLEARN_SOFT_VOTING` | `sklearn_soft_voting` | włącza `rf_sklearn` |
| `SAVE_PROBA` | `save_proba` (domyślnie `true`) | zapis rozkładu głosów (`y_proba`) w klasyfikacji, scenariusze `batch` i `online`; tylko do metryk, liczony poza pomiarem czasu |
| `SKIP_EXISTING` | `skip_existing` (domyślnie `false`) | to samo co `python testing.py <config> --resume`: metody, których wiersze z tymi samymi ustawieniami przebiegu już są w `out_file`, nie są liczone ponownie ([[storage#StoredRuns]]) |
| `N_TREES`, `MAX_DEPTH` | `[forest]` | przez [[#_n_trees]] i [[#_max_depth]] |
| `FOREST_PER_DATASET` | `[forest.per_dataset.*]` | tylko klucze z `FOREST_KEYS`; nieznany klucz → błąd |
| `METHODS` | `[[methods]]` | lista słowników przekazywana do [[registry#build_methods]] |
