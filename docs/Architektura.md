---
tags: [index, architektura]
---

# Architektura i przepływ danych

## Warstwy

```mermaid
flowchart LR
  cfg[config.toml] --> config
  config --> testing
  subgraph methods [src/methods]
    registry --> base
    ib_pruning & hyper & glee & margin & own & regression & voting --> base
    hyper & margin --> oob & validation
  end
  subgraph benchmarking [src/benchmarking]
    data
    forest_methods --> benchmark --> suite --> storage
  end
  testing --> registry
  testing --> data
  testing --> forest_methods
  storage --> pq[(data/results/*.parquet)]
  pq --> metrics --> summary
  pq --> binary
```

- **[[config]]** czyta `config.toml` (albo plik z `QI_CONFIG`) do stałych modułu.
- **[[testing]]** to pętla: zbiór → seed → las → metody → benchmark → zapis.
- **`methods`** nie zna configu ani plików wyników: dostaje las i dane, daje
  `(y_pred, n_used)`.
- **`benchmarking`** nie zna `config.toml`: uruchamia metody, mierzy czas i zapisuje
  **tylko surowe dane** (predykcje, liczby drzew, czasy).
- **`analysis/`** (katalog główny, poza `src/`) liczy metryki z pliku wyników, więc nowa metryka obejmuje też stare
  przebiegi.

## Jeden przebieg krok po kroku

1. [[config]] — walidacja ustawień, `forest_params(dataset)` daje `n_trees`, `max_depth`.
2. [[registry#build_methods]] — tworzy niedopasowane metody z bloków `[[methods]]`
   (najpierw raz, tylko żeby zwalidować config).
3. [[data#find_datasets]] → lista plików `.parquet`.
4. Dla każdego pliku: [[data#load_dataset]] → `X, y`.
5. Dla każdego seeda: `train_test_split` → (opcjonalnie) odłożenie zbioru walidacyjnego.
6. Dla każdego lasu (`train` / `train_no_val`, patrz [[testing#Wybór lasów]]):
   1. [[data#train_forest]] — trening równoległy, potem `n_jobs=None` (predykcja w jednym wątku).
   2. Nowe instancje metod, [[registry#methods_for_forest]] dzieli je między lasy.
   3. [[forest_methods#add_method]] → `method.fit(rf, X_train, y_train, X_val, y_val)`.
      Kalibracja: [[oob]] albo [[validation]].
   4. [[benchmark#run]] → [[forest_methods#run]] dla każdego scenariusza z [[modes]].
   5. [[benchmark#release]] — zwalnia las i dane.
   6. [[suite#add]] → [[benchmark#to_frame]] → [[storage#store_runs]].
7. Analiza: `python analysis/summary.py` ([[summary#main]]) albo [[binary]].

## Kontrakt metody

Każda metoda dziedziczy po [[base#InferenceMethod]]:

| Metoda | Co robi |
|---|---|
| `fit(rf, X_train, y_train, X_val, y_val)` | przygotowanie do lasu (drzewa, tablice progów, kalibracja) |
| `predict_batch(X)` | `(y_pred, n_used)` dla macierzy próbek |
| `predict_one(x)` | `(etykieta, n_used)` dla jednej próbki `(1, n_cech)` |

`n_used` to liczba drzew odpytanych dla próbki — z niej liczony jest koszt (`trees_frac`).

## Hierarchia klas

```mermaid
classDiagram
  InferenceMethod <|-- FixedVoting
  InferenceMethod <|-- SequentialPruning
  InferenceMethod <|-- SklearnRF
  InferenceMethod <|-- RegressionMethod
  FixedVoting <|-- FullVoting
  FixedVoting <|-- MarginEarlyStop
  SequentialPruning <|-- IBPruning
  SequentialPruning <|-- Hyper
  SequentialPruning <|-- Glee
  Hyper <|-- Own
  RegressionMethod <|-- SklearnRFReg
  RegressionMethod <|-- FullAveraging
  RegressionMethod <|-- SequentialRegression
  SequentialRegression <|-- IBRegression
  SequentialRegression <|-- GleeRegression
  SequentialRegression <|-- OwnRegression
```

Notatki: [[base]], [[voting]], [[ib_pruning]], [[hyper]], [[glee]], [[margin]], [[own]],
[[regression]], [[calibration]], [[own_regression]].
