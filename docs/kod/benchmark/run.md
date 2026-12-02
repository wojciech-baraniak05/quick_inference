---
tags: [moduł, skrypt]
źródło: src/testing.py
aliases: [testing.py]
---

# testing — `src/testing.py`

Skrypt główny benchmarku. Nie ma funkcji — to sekwencja komórek `# %%` (można je
uruchamiać w VS Code). Uruchomienie z `src/`:

```powershell
python testing.py ../configs/binary_config_main.toml
python testing.py ../configs/binary_config_main.toml --resume
```

## Komórka 1: wybór configu i importy
- Jeśli pierwszy argument kończy się na `.toml`, trafia do `QI_CONFIG` **przed**
  `import config` (w VS Code `sys.argv` to argumenty jądra, stąd sprawdzanie rozszerzenia).
- `--resume` w argumentach (albo `skip_existing = true` w configu) włącza pomijanie wierszy
  już zapisanych w `out_file` (niżej).
- Importuje [[config]], pakiet `benchmarking` i [[registry]].

## Komórka 2: walidacja i plan przebiegu
1. [[modes#check_modes]] na `cfg.MODES`.
2. (`folds`, `test_size` i `val_size` sprawdza już [[config]] przy imporcie.)
3. `OUT_FILE = DATA_DIR / cfg.OUT_FILE`.
4. [[registry#build_methods]] raz — tylko walidacja configu i lista nazw.
5. Ustala lasy na przebieg (patrz niżej).
6. [[data#find_datasets]] i wydruk ustawień: tryb podziału (`5-fold cross-validation per
   seed` albo `train/test split`), także nadpisań `per_dataset` dla zbiorów spoza listy —
   z dopiskiem „ignored”, żeby literówka była widoczna.

### Wybór lasów

| Warunek | `FORESTS` | Dzielenie metod |
|---|---|---|
| `val_size == 0` | `["train"]` | nie |
| `val_forest == "shared"` | `["train_no_val"]` | nie |
| jest metoda z `calib = "val"` | `["train", "train_no_val"]` | tak |
| brak metod `calib = "val"` | `["train"]` | tak |

Przy dzieleniu [[registry#methods_for_forest]] daje lasowi `train` metody OOB i bez
kalibracji, a lasowi `train_no_val` metody `calib = "val"`. Odniesienia idą do obu.

## Komórka 3: pętla główna
```
suite = BenchmarkSuite(OUT_FILE)            # scala części przerwanego przebiegu
stored = StoredRuns(OUT_FILE) jeśli resume
dla każdego pliku:
    X, y = load_dataset(path, DROP_COLUMNS)
    forest = cfg.forest_params(path.stem)
    stratified = can_stratify(y, TASK, FOLDS)   # klasyfikacja i każda klasa >= max(folds, 2)
    dla każdego seeda i (fold, train_idx, test_idx) z make_splits(y, seed, FOLDS, TEST_SIZE, stratified):
        X_test, y_test = X[test_idx], y[test_idx]
        jeśli val_size > 0: val_split(train_idx, ...) -> (fit_idx, val_idx)
            (val_size całego zbioru, stratyfikowany jak podział)
        dla każdego lasu z FORESTS:
            metadata = {...}
            methods = build_methods(...)        # nowe instancje!
            [methods_for_forest(...)]
            jeśli resume: bez metod, które mają w pliku wiersze dla wszystkich scenariuszy;
                          nic nie zostało -> las pominięty (bez treningu)
            rf = train_forest(...)
            m = ForestMethods(rf, [], X_f, y_f, X_v, y_v)
            m.add_method(...) dla każdej metody  # fit
            b = Benchmark(m, X_test, y_test, metadata, n_online, n_repeats, save_proba,
                          test_idx=test_idx)
            b.run(MODES); b.release(); suite.add(b)   # część w <out_file>.parts/
            log: czas całkowity, train, fit (suma), run, 3 najwolniejsze fity
```

- **Nowe instancje metod dla każdego lasu** — `fit` dopasowuje tablice do `T` i `l`,
  a kalibracja zależy od lasu. Wyniki pośrednie wspólne dla metod jednego lasu
  (predykcje out-of-bag i walidacyjne, ranking MARGIN, tablice HYPER, kalibracja regresji)
  liczone są raz na las ([[base#forest_memo]]).
- Błędy `ValueError` / `FileNotFoundError` w `add_method` (np. brak tablicy IB, za dużo
  stanów HYPER, `calib="val"` bez zbioru walidacyjnego) **pomijają metodę** z komunikatem
  pokazanym raz na parę (metoda, błąd).
- Podziały: [[data#make_splits]] (walidacja krzyżowa albo podział train/test, w
  klasyfikacji stratyfikowane), zbiór walidacyjny [[data#val_split]]. Gdy klasa ma za mało
  próbek do stratyfikacji, skrypt wypisuje ostrzeżenie i dzieli bez niej.
- Metadane przebiegu: `dataset, dataset_path, seed, folds, fold, stratified, task, n_trees,
  max_depth, test_size` (faktyczny udział testu), `val_size, drop_columns` (kolumny
  faktycznie pominięte w tym pliku), `forest_data, n_train,
  sklearn_soft_voting`, a do tego pochodzenie: `config` (ścieżka configu względem katalogu
  głównego) i `git_rev` ([[storage#code_version]]) — razem z [[benchmark#run_settings]]
  stają się kolumnami przebiegu w pliku ([[storage#run_columns]]).
- **Wznawianie** (`--resume`, `skip_existing`): tożsamość przebiegu jest składana przed
  treningiem z metadanych i [[benchmark#run_settings]] (`T = n_trees`, `l` = liczba klas
  w `y_f`), a [[storage#StoredRuns]] mówi, które pary (metoda, scenariusz) już są w pliku.
  Zastrzeżenia: [[Konfiguracja]].
- Log lasu: zbiór, `seed=` i `fold=` (przy walidacji krzyżowej), `train` (trening), `fit` (suma `fit` metod, [[forest_methods#add_method]]),
  `run` (pomiary i rozkład głosów) i trzy najwolniejsze `fit` — pokazuje, gdzie idzie czas.

## Komórka 4: zapis
[[suite#save]] scala części z `out_file` jednym zapisem. Gdy się nie uda (np. plik otwarty
w innym programie), skrypt kończy się komunikatem, a części zostają do następnego
uruchomienia. Metryki liczy się osobno: `python analysis/summary.py` ([[summary]]).

Zobacz też: [[Architektura]].
