---
tags: [moduł, skrypt]
źródło: src/testing.py
aliases: [testing.py]
---

# testing — `src/testing.py`

Skrypt główny benchmarku. Nie ma funkcji — to sekwencja komórek `# %%` (można je
uruchamiać w VS Code). Uruchomienie z `src/`:

```powershell
python testing.py ../configs/classification_all.toml
```

## Komórka 1: wybór configu i importy
- Jeśli pierwszy argument kończy się na `.toml`, trafia do `QI_CONFIG` **przed**
  `import config` (w VS Code `sys.argv` to argumenty jądra, stąd sprawdzanie rozszerzenia).
- Importuje [[config]], pakiet `benchmarking` i [[registry]].

## Komórka 2: walidacja i plan przebiegu
1. [[modes#check_modes]] na `cfg.MODES`.
2. Sprawdza `0 <= val_size < 1 - test_size`.
3. `OUT_FILE = DATA_DIR / cfg.OUT_FILE`.
4. [[registry#build_methods]] raz — tylko walidacja configu i lista nazw.
5. Ustala lasy na seed (patrz niżej).
6. [[data#find_datasets]] i wydruk ustawień (także nadpisań `per_dataset` dla zbiorów
   spoza listy — z dopiskiem „ignored”, żeby literówka była widoczna).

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
dla każdego pliku:
    X, y = load_dataset(path, DROP_COLUMNS)
    forest = cfg.forest_params(path.stem)
    dla każdego seeda:
        train_test_split(test_size, seed)
        jeśli val_size > 0: drugi split X_train na (X_fit, X_val)
            z test_size = val_size / (1 - test_size)
        dla każdego lasu z FORESTS:
            rf = train_forest(...)
            methods = build_methods(...)        # nowe instancje!
            [methods_for_forest(...)]
            m = ForestMethods(rf, [], X_f, y_f, X_v, y_v)
            m.add_method(...) dla każdej metody  # fit
            b = Benchmark(m, X_test, y_test, metadata, n_online, n_repeats, save_proba)
            b.run(MODES); b.release(); suite.add(b)
```

- **Nowe instancje metod dla każdego lasu** — `fit` dopasowuje tablice do `T` i `l`,
  a kalibracja zależy od lasu.
- Błędy `ValueError` / `FileNotFoundError` w `add_method` (np. brak tablicy IB, za dużo
  stanów HYPER, `calib="val"` bez zbioru walidacyjnego) **pomijają metodę** z komunikatem
  pokazanym raz na parę (metoda, błąd).
- Metadane przebiegu: `dataset, dataset_path, seed, task, n_trees, max_depth, test_size,
  val_size, drop_columns` (kolumny faktycznie pominięte w tym pliku), `forest_data, n_train,
  sklearn_soft_voting`, a do tego pochodzenie: `config` (ścieżka configu względem katalogu
  głównego) i `git_rev` ([[storage#code_version]]) — razem z polami z [[benchmark#Benchmark — konstruktor]] stają się
  kolumnami przebiegu w pliku ([[storage#run_columns]]).

## Komórka 4: zapis
[[suite#save]] dopisuje przebiegi, których zapis w trakcie się nie udał. Metryki liczy się
osobno: `python analysis/summary.py` ([[summary]]).

Zobacz też: [[Architektura]].
