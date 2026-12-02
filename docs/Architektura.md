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
    own_regression --> regression
    regression --> calibration & oob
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
- **[[testing]]** to pętla: zbiór → seed → fold → las → metody → benchmark → zapis.
- **`methods`** nie zna configu ani plików wyników: dostaje las i dane, daje
  `(y_pred, n_used)`.
- **`benchmarking`** nie zna `config.toml`: uruchamia metody, mierzy czas i zapisuje
  **tylko surowe dane** (predykcje, liczby drzew, czasy).
- **`analysis/`** (katalog główny, poza `src/`) liczy metryki z pliku wyników, więc nowa metryka obejmuje też stare
  przebiegi.

| Warstwa | Pliki | Odpowiedzialność |
|---|---|---|
| konfiguracja | `config.toml`, [[config]] | jedyne miejsce z parametrami badania ([[Konfiguracja]]) |
| metody | `src/methods/` | *jak* przewidywać; każda metoda zwraca predykcję i liczbę odpytanych drzew ([[Przegląd metod]]) |
| benchmark | `src/benchmarking/` | *jak mierzyć*: predykcje, liczby drzew, czasy do pliku wyników; nie liczy metryk i nie zna `config.toml` |
| analiza | `analysis/` | metryki z pliku wyników, podsumowanie, koszt przy tej samej zgodności, raport i testy statystyczne |
| skrypt | [[testing]] | łączy config z benchmarkiem |
| dane | `src/data_generate/` | generowanie i pobieranie zbiorów |

## Jeden przebieg krok po kroku

1. [[config]] — walidacja ustawień, `forest_params(dataset)` daje `n_trees`, `max_depth`.
2. [[registry#build_methods]] — tworzy niedopasowane metody z bloków `[[methods]]`
   (najpierw raz, tylko żeby zwalidować config).
3. [[data#find_datasets]] → lista plików `.parquet`.
4. Dla każdego pliku: [[data#load_dataset]] → `X, y`.
5. Dla każdego seeda i foldu: [[data#make_splits]] (walidacja krzyżowa albo podział
   train/test, w klasyfikacji stratyfikowane) → (opcjonalnie) odłożenie zbioru
   walidacyjnego ([[data#val_split]]).
6. Dla każdego lasu (`train` / `train_no_val`, patrz [[testing#Wybór lasów]]):
   1. [[data#train_forest]] — trening równoległy, potem `n_jobs=None` (predykcja w jednym wątku).
   2. Nowe instancje metod, [[registry#methods_for_forest]] dzieli je między lasy.
   3. [[forest_methods#add_method]] → `method.fit(rf, X_train, y_train, X_val, y_val)`.
      Kalibracja: [[oob]] albo [[validation]]; wyniki wspólne dla metod lasu liczone raz
      ([[base#forest_memo]]).
   4. [[benchmark#run]] → [[forest_methods#run]] dla każdego scenariusza z [[modes]].
   5. [[benchmark#release]] — zwalnia las i dane.
   6. [[suite#add]] → [[benchmark#to_frame]] → plik części `<out_file>.parts/`.
   (Z `--resume` przed treningiem: metody już zapisane w pliku są pomijane, a las bez
   niczego do policzenia nie powstaje — [[storage#StoredRuns]].)
7. [[suite#save]] → [[storage#store_runs]]: wszystkie części scalone z plikiem wyników
   jednym zapisem.
8. Analiza: `python analysis/summary.py` ([[summary#main]]) albo [[binary]].

## Diagram sekwencji

`src/testing.py` dla domyślnego `config.toml` (`task = "classification"`,
`datasets = ["generated/binary"]`, seedy 1–10, `batch` i `online`, 501 drzew,
`max_depth = 5`, dziewięć metod: `full_voting`, `IB_pi98`, `HYPER_pi98`, `GLEE_pi98_rand`,
`MARGIN_k0`, `MARGINPI_pi98`, `MARGINWC_pi98`, `OWN_lam0.5_pi98`, `OWN_lam0.5_pi98_glee`;
`rf_sklearn` jest wyłączony przez `sklearn_soft_voting = false`, a `val_size = 0`, więc
jest jeden las na przebieg).

```mermaid
sequenceDiagram
  participant T as testing.py
  participant R as methods<br/>registry
  participant D as benchmarking<br/>data
  participant F as ForestMethods
  participant M as InferenceMethod<br/>×9
  participant B as Benchmark
  participant S as BenchmarkSuite

  Note over T: import config<br/>config.py czyta config.toml (tomllib)<br/>do TASK, DATASETS, SEEDS, MODES,<br/>N_TREES, MAX_DEPTH, METHODS …
  T->>R: build_methods(METHODS, SKLEARN_SOFT_VOTING, TASK)
  R-->>T: 9 niedopasowanych metod (walidacja configu)
  T->>D: find_datasets(DATASETS)
  D-->>T: ścieżki data/generated/binary/*.parquet
  T->>S: BenchmarkSuite(out_file = data/results/binary.parquet)

  loop każdy plik .parquet
    T->>D: load_dataset(path, DROP_COLUMNS)
    D-->>T: X, y
    loop każdy seed 1, 2 i fold 0 … 4
      T->>D: make_splits(y, seed, folds = 5)
      D-->>T: train_idx, test_idx (każda próbka w teście raz na seed)
      opt val_size > 0
        T->>D: val_split(train_idx, y, val_size, 1/5, seed)
        Note over T: X_val, y_val odłożone z treningu<br/>(inaczej None)
      end
      T->>D: train_forest(X_train, y_train, 501, 5, seed, TASK)
      D-->>T: rf (RandomForestClassifier)
      T->>R: build_methods(...)
      R-->>T: nowe instancje metod
      T->>F: ForestMethods(rf, [], X_train, y_train, X_val, y_val)
      loop każda metoda
        T->>F: add_method(method)
        F->>M: fit(rf, X_train, y_train, X_val, y_val)
        Note over M: IB czyta data/tablice/T501_L2_pi98.npz<br/>HYPER, OWN, MARGIN* kalibrują się na głosach OOB<br/>(calib = "val": na X_val, y_val)<br/>GLEE liczy tablicę z T i pi
        M-->>F: dopasowana metoda z progami stopu
      end
      T->>B: Benchmark(m, X_test, y_test, metadane, N_ONLINE, N_REPEATS, SAVE_PROBA)
      T->>B: run(MODES)
      loop scenariusz batch, online
        B->>F: run(pierwsze n wierszy X_test, mode, n_repeats, proba)
        F->>M: predict_votes_batch(X) albo predict_votes_one(x) (regresja: predict_*)
        M-->>F: y_pred, n_used, głosy odpytanych drzew
        opt save_proba (klasyfikacja)
          F->>M: proba_from_votes(głosy, n_used), poza pomiarem czasu
          M-->>F: rozkład głosów odpytanych drzew
        end
        F-->>B: Y_pred, N_used, times
      end
      T->>B: release()
      T->>S: add(b)
      S->>B: to_frame()
      B-->>S: surowe wiersze, po jednym na scenariusz i metodę
      Note over S: zapis ramki jako pliku części (out_file.parts/)
    end
  end

  T->>S: save()
  Note over S: store_runs scala wszystkie części z plikiem wyników jednym zapisem<br/>(te same ustawienia, scenariusz i metoda zastępują zapisany wiersz)
```

Metryki nie są częścią benchmarku — liczy je potem `analysis/` z pliku:

```mermaid
sequenceDiagram
  participant U as python<br/>analysis/summary.py
  participant P as data/results/<br/>binary.parquet
  participant A as analysis<br/>metrics

  U->>P: pd.read_parquet
  P-->>U: surowe wiersze (ustawienia, mode, method, time_s, y_true, y_pred, n_used)
  U->>A: compute_metrics(raw)
  Note over A: dla przebiegu i scenariusza: method_metrics<br/>(accuracy, f1, agree_*, speedup_vs_*, trees_*)
  A-->>U: te same wiersze z kolumnami metryk
  Note over U: summary: średnie po seedach dla zbioru i metody<br/>check_pi: przebiegi z agree_full < pi
```

### Co płynie po strzałkach

| Dane | Skąd | Dokąd |
|---|---|---|
| stałe (`TASK`, `DATASETS`, `SEEDS`, `MODES`, `N_TREES`, `MAX_DEPTH`, `METHODS`, …) | [[config]] z `config.toml` | tylko `testing.py`; `methods` i `benchmarking` nie czytają configu |
| `list[InferenceMethod]` (niedopasowane) | [[registry#build_methods]]: blok `[[methods]]` = wywołanie konstruktora; `rf_sklearn` na początku przy `sklearn_soft_voting = true`; bloki z `enabled = false` i drugiego zadania pomijane | [[forest_methods#add_method]] |
| `X, y` | [[data#load_dataset]] z `.parquet` | [[data#make_splits]] |
| `train_idx`, `test_idx` | [[data#make_splits]]: indeksy wierszy; `test_idx` permutowane | `X[test_idx]` → `Benchmark`, zapis w kolumnie `test_idx` |
| `X_val, y_val` | [[data#val_split]] części uczącej przy `val_size > 0` (inaczej `None`); las ich nie widzi | `fit` metod z `calib = "val"` |
| `rf` | [[data#train_forest]] na `X_train, y_train` | `ForestMethods`, potem `fit` każdej metody |
| progi stopu (`threshold`, `voters`) | `fit` metody: IB z pliku `.npz`, HYPER / OWN / MARGIN z predykcji OOB na `X_train` (albo na `X_val`), GLEE z `T` i `pi` | `predict_batch` / `predict_one` |
| `Y_pred, N_used, times` (wiersz na metodę) | [[forest_methods#run]] na `X_test` | [[benchmark#to_frame]] |
| rozkład głosów `proba` (klasyfikacja, `save_proba = true`) | [[forest_methods#run]] z głosów mierzonego `predict_votes_*`, poza pomiarem czasu (`proba_from_votes`) | [[benchmark#to_frame]] (kolumny `y_proba`, `proba_classes`) |
| surowe wiersze | `Benchmark.to_frame()` | [[storage#store_runs]] → plik `.parquet` |
| tabela metryk | [[metrics#compute_metrics]] z pliku | [[summary]], własna analiza |

## Kontrakt metody

Każda metoda dziedziczy po [[base#InferenceMethod]]:

| Metoda | Co robi |
|---|---|
| `fit(rf, X_train, y_train, X_val, y_val)` | przygotowanie do lasu (drzewa, tablice progów, kalibracja) |
| `predict_batch(X)` | `(y_pred, n_used)` dla macierzy próbek |
| `predict_one(x)` | `(etykieta, n_used)` dla jednej próbki `(1, n_cech)` |
| `predict_proba_batch(X)`, `predict_proba_one(x)` | klasyfikacja: rozkład głosów odpytanych drzew, tylko do metryk (`save_proba`) |

`n_used` to liczba drzew odpytanych dla próbki — z niej liczony jest koszt (`trees_frac`).

## Hierarchia klas

```mermaid
classDiagram
  InferenceMethod <|-- FixedVoting
  InferenceMethod <|-- SequentialPruning
  InferenceMethod <|-- SklearnRF
  InferenceMethod <|-- RegressionMethod
  FixedVoting <|-- FullVoting
  FixedVoting <|-- RankedVoting
  RankedVoting <|-- MarginEarlyStop
  RankedVoting <|-- MarginPi
  RankedVoting <|-- MarginWorstCase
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
