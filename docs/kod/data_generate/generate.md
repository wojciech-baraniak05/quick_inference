---
tags: [moduł, dane]
źródło: data_generate/generate.py
aliases: [generate.py, generate_datasets.py]
---

# generate — `data_generate/generate.py`

Generuje syntetyczne zbiory `.parquet` do `data/generated/{binary,multiclass,regression}/`,
małe zbiory kontrolne do `data/generated/sanity/` i opis wszystkich plików
`data/generated/manifest.csv`. Format: kolumny `f0, f1, …` i `target` (czyta je
[[data#load_dataset]]). `SEED` pochodzi z `config.toml` ([[config#config_seed]]).
Lista zbiorów i powody podziału: [[Zbiory danych]].

```
python -m data_generate.generate
```

## Definicje zbiorów (stałe modułu)

- `BINARY` — `make_classification`, 2 klasy: małe / duże, niezbalansowane, rzadkie
  zdarzenia, dużo cech, zaszumione etykiety (`flip_y`), trudne nieliniowe
  (`n_clusters_per_class`), współliniowe nieskalowane, z outlierami,
- `MULTICLASS` — analogiczne dla 3–20 klas,
- `REGRESSION` — `make_regression` (liniowe; `effective_rank` daje współliniowość),
- `NONLINEAR_REGRESSION` — `make_friedman1` (nieliniowa zależność od 5 pierwszych cech).
- `GENERATORS` łączy generator, zbiory i zadanie (`binary` / `multiclass` / `regression`).
- `OUTLIERS` — zbiory, w których 2% wierszy dostaje szum normalny o odchyleniu `10 × std`
  cechy ([[#add_outliers]]).
- `SANITY` — `binary_small`, `binary_check`, `multi_small`, `multi_check`, `reg_small`,
  `reg_check`: zapisywane do `sanity/`, więc `datasets = ["generated/binary"]` w configu ich
  nie bierze. W folderach zadań zostaje 8 zbiorów binarnych, 9 wieloklasowych i 6
  regresyjnych.

## dataset_seed
```python
def dataset_seed(name: str) -> int
```
Ziarno zbioru: `SeedSequence([SEED, crc32(name)])`, pierwsze 32 bity. Jest stałe dla danego
`SEED` z [[config]] i nazwy, różne dla różnych nazw (sprawdzał to
`tests/test_data_generate.py`, usunięty 2.12.2026 razem z testami spoza biblioteki,
[[Testy#Decyzje]]), więc:
- zbiory o tych samych parametrach nie dzielą wierszy (wcześniej wszystkie miały
  `random_state=SEED`, przez co `noisy_labels` i `outliers` miały 19 600 wspólnych wierszy
  z 20 000, `reg_noisy` i `reg_outliers` tak samo),
- dodanie albo usunięcie zbioru nie zmienia pozostałych.

`crc32`, a nie `hash()`, bo `hash` napisu zależy od `PYTHONHASHSEED` i zmienia się między
uruchomieniami. Ziarno trafia do `random_state` generatora i do `rng` outlierów.

## add_outliers
```python
def add_outliers(X, fraction, scale, seed) -> None
```
W miejscu dodaje do `fraction · n` losowych wierszy `X` szum `N(0, scale · std cechy)`;
`rng = default_rng(seed)`.

## remove_stale
```python
def remove_stale(keep: set[Path]) -> None
```
Usuwa z `data/generated/{binary,multiclass,regression,sanity}` pliki `.parquet` spoza `keep`
(zbiory usunięte ze skryptu albo przeniesione, np. `binary_small` z `binary/` do `sanity/`)
i wypisuje `removed …`. Inne pliki i katalogi zostają.

## main
```python
def main() -> None
```
Dla każdego zbioru: generacja z `random_state=dataset_seed(name)`, ewentualne outliery,
zapis `.parquet` do `sanity/` albo folderu zadania i wydruk rozmiaru / liczby klas. Potem
[[#remove_stale]] i zapis manifestu.

## manifest.csv

Wiersz na zbiór:

| Kolumna | Znaczenie |
|---|---|
| `name` | nazwa zbioru (nazwa pliku bez `.parquet`) |
| `path` | ścieżka względem `data/`, jak `dataset_path` w pliku wyników, np. `generated/sanity/binary_small.parquet` |
| `task` | `binary` / `multiclass` / `regression` (także dla zbiorów z `sanity/`) |
| `generator` | funkcja scikit-learn, np. `make_classification` |
| `params` | argumenty generatora jako JSON (bez `random_state`); zbiory z outlierami mają dodatkowo klucz `outliers` z argumentami [[#add_outliers]] |
| `seed` | `dataset_seed(name)`, czyli `random_state` generatora |
| `rows`, `n_features`, `n_classes` | rozmiar; `n_classes` puste w regresji |
