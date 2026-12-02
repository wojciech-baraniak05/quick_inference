---
tags: [moduł, skrypt]
źródło: src/quick_inference/benchmark/run.py
aliases: [run.py, testing.py]
---

# run — `src/quick_inference/benchmark/run.py`

Pętla benchmarku: zbiór → seed → fold → las(y) → nowe instancje metod → pomiar → zapis.
Uruchomienie z dowolnego katalogu (`__main__.py` woła [[#main]]):

```powershell
python -m quick_inference.benchmark                                    # config.toml
python -m quick_inference.benchmark configs/binary_config_main.toml
python -m quick_inference.benchmark configs/binary_config_main.toml --resume
```

Do 2026-12-02 był to skrypt `src/testing.py` bez funkcji (komórki `# %%`), uruchamiany
z `src/`, a plik configu trafiał do zmiennej środowiskowej `QI_CONFIG` przed importem
`config` ([[Decyzje projektowe#Pakiet quick_inference]]).

## main
```python
def main(argv=None) -> None
```
`argparse`: opcjonalna ścieżka configu (domyślnie `config.toml`; względem bieżącego
katalogu albo katalogu głównego, [[config#config_path]]) i `--resume`. Wczytuje
[[config#load_config]] i uruchamia [[#Runner]].

## plan_forests
```python
def plan_forests(cfg, methods) -> (list[ForestData], bool)
```
Lasy jednego podziału i czy dzielić między nie metody.

### Wybór lasów

| Warunek | lasy | Dzielenie metod |
|---|---|---|
| `val_size == 0` | `["train"]` | nie |
| `val_forest == "shared"` | `["train_no_val"]` | nie |
| jest metoda z `calib = "val"` | `["train", "train_no_val"]` | tak |
| brak metod `calib = "val"` | `["train"]` | tak |

Przy dzieleniu [[registry#methods_for_forest]] daje lasowi `train` metody OOB i bez
kalibracji, a lasowi `train_no_val` metody `calib = "val"`. Odniesienia idą do obu.

## print_header
Wydruk ustawień przed pierwszym lasem: config i wersja kodu, tryb podziału (`5-fold
cross-validation per seed` albo `train/test split`), las, lasy na podział, nadpisania
`per_dataset` — także dla zbiorów spoza listy, z dopiskiem „ignored”, żeby literówka była
widoczna — metody i plik wyników.

## iter_splits
```python
def iter_splits(cfg, X, y, stratified) -> Iterator[(seed, fold, test_idx, dane lasów)]
```
Dla każdego seeda i (fold, train_idx, test_idx) z [[data#make_splits]]: dane lasu
`"train"` = `(X[train_idx], y[train_idx], None, None)`, a przy `val_size > 0` także
`"train_no_val"` = część ucząca bez zbioru walidacyjnego ([[data#val_split]], `val_size`
całego zbioru, stratyfikowany jak podział) razem z `(X_val, y_val)`.

## Runner

Stan jednego uruchomienia: config, `out_file`, [[suite#BenchmarkSuite]], przy wznawianiu
[[storage#StoredRuns]], zgłoszone już pominięcia metod i licznik pominiętych par.

### Runner — konstruktor
- `resume = --resume or skip_existing`.
- [[registry#build_methods]] raz — tylko walidacja configu przed pierwszym lasem i lista
  nazw; [[#plan_forests]]; [[data#find_datasets]].
- `BenchmarkSuite(out_file)` scala części przerwanego przebiegu.

### run
[[#print_header]], [[#run_dataset]] dla każdego zbioru, na końcu [[suite#save]] — scala
części z `out_file` jednym zapisem. Gdy się nie uda (np. plik otwarty w innym programie),
kończy się komunikatem, a części zostają do następnego uruchomienia. Metryki liczy się
osobno: `python analysis/summary.py` ([[summary]]).

### run_dataset
[[data#load_dataset]], [[data#can_stratify]] (klasyfikacja i każda klasa ma
>= max(folds, 2) próbek; inaczej ostrzeżenie i podział bez stratyfikacji),
`cfg.forest_params(zbiór)`, a potem [[#run_forest]] dla każdego przebiegu z
[[#iter_splits]] i każdego lasu z [[#plan_forests]].

Metadane przebiegu: `dataset, dataset_path, seed, folds, fold, stratified, task, n_trees,
max_depth, test_size` (faktyczny udział testu), `val_size, drop_columns` (kolumny
faktycznie pominięte w tym pliku), `forest_data, n_train, sklearn_soft_voting`, a do tego
pochodzenie: `config` (ścieżka configu względem katalogu głównego) i `git_rev`
([[storage#code_version]]) — razem z [[runner#run_settings]] stają się kolumnami
przebiegu w pliku ([[storage#run_columns]]).

### todo_methods
Nowe instancje metod dla lasu ([[registry#build_methods]], przy dzieleniu
[[registry#methods_for_forest]]). **Nowe instancje dla każdego lasu** — `fit` dopasowuje
tablice do `T` i `l`, a kalibracja zależy od lasu. Wyniki pośrednie wspólne dla metod
jednego lasu (predykcje out-of-bag i walidacyjne, ranking MARGIN, tablice HYPER,
kalibracja regresji) liczone są raz na las ([[base#forest_memo]]).

**Wznawianie** (`--resume`, `skip_existing`): tożsamość przebiegu jest składana przed
treningiem z metadanych i [[runner#run_settings]] (`T = n_trees`, `l` = liczba klas
w `y_f`), a [[storage#StoredRuns]] mówi, które pary (metoda, scenariusz) już są w pliku;
metody, które mają wiersze dla wszystkich scenariuszy, odpadają. Zastrzeżenia:
[[Konfiguracja]].

### run_forest
```
methods = todo_methods(...)          # nic nie zostało -> las pominięty (bez treningu)
rf = train_forest(...)
m = ForestMethods(rf, [], X_f, y_f, X_v, y_v); m.add_method(...) dla każdej metody  # fit
b = Benchmark(m, X_test, y_test, metadata, n_online, n_repeats, save_proba, test_idx)
b.run(modes); suite.add(b)           # część w <out_file>.parts/
log: czas całkowity, train, fit (suma), run, 3 najwolniejsze fity
```

- Błędy `ValueError` / `FileNotFoundError` w `add_method` (np. brak tablicy IB, za dużo
  stanów HYPER, `calib="val"` bez zbioru walidacyjnego) **pomijają metodę** z komunikatem
  pokazanym raz na parę (metoda, błąd).
- Las, metody i benchmark są zmiennymi lokalnymi funkcji, więc pamięć wraca po zapisie
  przebiegu (wcześniej służyło temu `Benchmark.release()`).
- Log lasu: zbiór, `seed=` i `fold=` (przy walidacji krzyżowej), `train` (trening), `fit`
  (suma `fit` metod, [[runner#add_method]]), `run` (pomiary i rozkład głosów) i trzy
  najwolniejsze `fit` — pokazuje, gdzie idzie czas.

Zobacz też: [[Architektura]].
