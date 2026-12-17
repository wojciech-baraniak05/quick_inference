---
tags: [index, architektura]
---

# Architektura i przepływ danych

## Warstwy

```mermaid
flowchart LR
  cfg[config.toml] --> config
  subgraph methods [quick_inference]
    registry --> base
    ib_pruning & hyper & glee & margin & own & regression & voting --> base
    hyper & margin --> oob & validation
    own_regression --> regression
    regression --> calibration & oob
  end
  subgraph benchmark [benchmark]
    modes --> config --> run
    run --> data
    run --> measure --> storage
    modes --> measure
  end
  run --> registry
  storage --> pq[(data/results/*.parquet)]
  pq --> metrics --> summary
  pq --> binary
```

Instalowana biblioteka `quick_inference` (`src/quick_inference/`) zawiera **tylko metody**
i tablice progów IB. Benchmark (`benchmark/`), skrypty danych (`data_generate/`) i analiza
(`analysis/`) to narzędzia badań w repozytorium: nie są instalowane i uruchamia się je
z katalogu głównego przez `python -m ...`; nic nie dopisuje ścieżek do `sys.path`
([[Decyzje projektowe#Pakiet quick_inference]]).

- **[[config]]** wczytuje `config.toml` (albo plik z argumentu) do obiektu `Config`.
- **[[run]]** to pętla: zbiór → seed → fold → las → metody → benchmark → zapis. Tylko on
  zna `Config`.
- **`methods`** nie zna configu ani plików wyników: dostaje las i dane, daje
  `(y_pred, n_used)`. Nie importuje niczego spoza siebie; tablice IB są w pakiecie
  (`src/quick_inference/tables/`).
- **Pomiar w `benchmark`** ([[measure]], [[storage]], [[data]]) nie zna
  configu: uruchamia metody, mierzy czas i zapisuje **tylko surowe dane** (predykcje,
  liczby drzew, czasy).
- **`analysis/`** (katalog główny, poza biblioteką) liczy metryki z pliku wyników, więc nowa metryka obejmuje też stare
  przebiegi.

| Warstwa | Pliki | Odpowiedzialność |
|---|---|---|
| konfiguracja | `config.toml`, [[config]] | jedyne miejsce z parametrami badania ([[Konfiguracja]]) |
| metody (biblioteka) | `src/quick_inference/` | *jak* przewidywać; każda metoda zwraca predykcję i liczbę odpytanych drzew ([[Przegląd metod]]) |
| benchmark | `benchmark/` | *jak mierzyć*: predykcje, liczby drzew, czasy do pliku wyników; nie liczy metryk; config i pętla ([[run]]) łączą ustawienia z pomiarem |
| analiza | `analysis/` | metryki z pliku wyników, podsumowanie, koszt przy tej samej zgodności, raport i testy statystyczne |
| analiza niezależna | `analysis2/` | ta sama warstwa napisana od nowa, bez kodu `analysis/` ([[binary_analysis]], [[multiclass_analysis]], [[regression_analysis]]): pliki CSV z pliku wyników |
| strojenie | `tuning/` | bayesowskie strojenie hiperparametrów lasu (Optuna), raport CSV; nie zmienia benchmarku ([[tuning]]) |
| dane | `data_generate/` | generowanie i pobieranie zbiorów |

## Jeden przebieg krok po kroku

1. [[config#load_config]] — walidacja ustawień, `forest_variants(dataset)` daje lasy
   jednego podziału ([[config#ForestSpec]]: `n_trees`, `max_depth`, `class_weight`; lista
   wartości = osobny las).
2. [[methods#build_methods]] — tworzy niedopasowane metody z bloków `[[methods]]`
   (najpierw raz, żeby zwalidować config; [[run#plan_forests]] ustala z nich lasy podziału
   i metody każdego lasu).
3. [[data#find_datasets]] → lista plików `.parquet`.
4. Dla każdego pliku: [[data#load_dataset]] → `X, y`.
5. Dla każdego seeda i foldu: [[data#make_splits]] (walidacja krzyżowa albo podział
   train/test, w klasyfikacji stratyfikowane) → (opcjonalnie) odłożenie zbioru
   walidacyjnego ([[data#val_split]]).
6. Dla każdego lasu (`train` / `train_no_val`, patrz [[run#Wybór lasów]]):
   1. [[run#run_metadata]] — cała tożsamość przebiegu, przed treningiem.
   2. Nowe instancje metod tego lasu ([[run#todo_methods]]).
   3. [[data#train_forest]] — trening równoległy, potem `n_jobs=None` (predykcja w jednym wątku).
   4. [[measure#add_method]] → `method.fit(rf, X_train, y_train, X_val, y_val)`.
      Kalibracja: [[calib_data]] albo [[calib_data#Zbiór walidacyjny]]; wyniki wspólne dla metod lasu liczone raz
      ([[memo#forest_memo]]).
   5. [[measure#measure_forest]] → [[measure#ForestMethods.run]] dla każdego scenariusza z [[modes#Scenariusze]].
   6. [[storage#add]] (wiersze z kolumnami przebiegu z kroku 1) → plik części `<out_file>.parts/`.
   (Z `--resume` przed treningiem: metody już zapisane w pliku są pomijane, a las bez
   niczego do policzenia nie powstaje — [[storage#StoredRuns]].)
7. [[storage#save]] → [[storage#store_runs]]: wszystkie części scalone z plikiem wyników
   jednym strumieniowym zapisem (przebieg = grupa wierszy Parquet).
8. Analiza: `python -m analysis.summary` ([[summary#main]]) albo [[binary]].

## Diagram sekwencji

`benchmark/run.py` dla domyślnego `config.toml` (`task = "classification"`,
`datasets = ["generated/binary"]`, seedy 1–10, `batch` i `online`, 501 drzew,
`max_depth = 5`, dziewięć metod: `full_voting`, `IB_pi98`, `HYPER_pi98`, `GLEE_pi98_rand`,
`MARGIN_k0`, `MARGINPI_pi98`, `MARGINWC_pi98`, `OWN_lam0.5_pi98`, `OWN_lam0.5_pi98_glee`;
`rf_sklearn` jest wyłączony przez `sklearn_soft_voting = false`, a `val_size = 0`, więc
jest jeden las na przebieg).

```mermaid
sequenceDiagram
  participant T as run.py
  participant R as methods<br/>registry
  participant D as benchmark<br/>data
  participant F as ForestMethods
  participant M as InferenceMethod<br/>×9
  participant B as measure_forest
  participant S as BenchmarkSuite

  Note over T: cfg = load_config(path)<br/>config.py czyta config.toml (tomllib)<br/>do task, datasets, seeds, modes,<br/>n_trees, max_depth, methods …
  T->>R: build_methods(cfg.methods, cfg.sklearn_soft_voting, cfg.task)
  R-->>T: 9 niedopasowanych metod (walidacja configu)
  T->>D: find_datasets(cfg.datasets)
  D-->>T: ścieżki data/generated/binary/*.parquet
  T->>S: BenchmarkSuite(out_file = data/results/binary.parquet)
  T->>S: recover()

  loop każdy plik .parquet
    T->>D: load_dataset(path, cfg.drop_columns)
    D-->>T: X, y
    loop każdy seed 1, 2 i fold 0 … 4
      T->>D: make_splits(y, seed, folds = 5)
      D-->>T: train_idx, test_idx (każda próbka w teście raz na seed)
      opt val_size > 0
        T->>D: val_split(train_idx, y, val_size, 1/5, seed)
        Note over T: X_val, y_val odłożone z treningu<br/>(inaczej None)
      end
      Note over T: metadata = run_metadata(...)<br/>tożsamość przebiegu przed treningiem
      T->>D: train_forest(X_train, y_train, 501, 5, seed, cfg.task)
      D-->>T: rf (RandomForestClassifier)
      T->>R: build_methods(...)
      R-->>T: nowe instancje metod
      T->>F: ForestMethods(rf, X_train, y_train, X_val, y_val)
      loop każda metoda
        T->>F: add_method(method)
        F->>M: fit(rf, X_train, y_train, X_val, y_val)
        Note over M: IB czyta src/quick_inference/tables/T501_L2_pi98.npz<br/>HYPER, OWN, MARGIN* kalibrują się na głosach OOB<br/>(calib = "val": na X_val, y_val)<br/>GLEE liczy tablicę z T i pi
        M-->>F: dopasowana metoda z progami stopu
      end
      T->>B: measure_forest(fm, X_test, y_test, test_idx, cfg.modes, n_online, n_repeats, save_proba)
      loop scenariusz batch, online
        B->>F: run(pierwsze n wierszy X_test, mode, n_repeats, proba)
        F->>M: predict_votes_batch(X) albo predict_votes_one(x) (regresja: predict_*)
        M-->>F: y_pred, n_used, głosy odpytanych drzew
        opt save_proba (klasyfikacja)
          F->>M: proba_from_votes(głosy, n_used), poza pomiarem czasu
          M-->>F: rozkład głosów odpytanych drzew
        end
        F-->>B: ModeResult(y_pred, n_used, times, proba)
      end
      B-->>T: surowe wiersze, po jednym na scenariusz i metodę
      T->>S: add(wiersze + kolumny przebiegu z metadata)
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
| `Config` (`task`, `datasets`, `seeds`, `modes`, `n_trees`, `max_depth`, `methods`, …) | [[config#load_config]] z `config.toml` | tylko [[run]]; `methods` i pomiar w `benchmark` nie czytają configu |
| `list[InferenceMethod]` (niedopasowane) | [[methods#build_methods]]: blok `[[methods]]` = wywołanie konstruktora; `rf_sklearn` na początku przy `sklearn_soft_voting = true`; bloki z `enabled = false` i drugiego zadania pomijane | [[measure#add_method]] |
| `X, y` | [[data#load_dataset]] z `.parquet` | [[data#make_splits]] |
| `train_idx`, `test_idx` | [[data#make_splits]]: indeksy wierszy; `test_idx` permutowane | `X[test_idx]` → [[measure#measure_forest]], zapis w kolumnie `test_idx` |
| `X_val, y_val` | [[data#val_split]] części uczącej przy `val_size > 0` (inaczej `None`); las ich nie widzi | `fit` metod z `calib = "val"` |
| `rf` | [[data#train_forest]] na `X_train, y_train` | `ForestMethods`, potem `fit` każdej metody |
| progi stopu (`threshold`, `voters`) | `fit` metody: IB z pliku `.npz`, HYPER / OWN / MARGIN z predykcji OOB na `X_train` (albo na `X_val`), GLEE z `T` i `pi` | `predict_batch` / `predict_one` |
| `ModeResult(y_pred, n_used, times, proba)` (wiersz na metodę) | [[measure#ForestMethods.run]] na `X_test` | [[measure#measure_forest]] |
| rozkład głosów `proba` (klasyfikacja, `save_proba = true`) | [[measure#ForestMethods.run]] z głosów mierzonego `predict_votes_*`, poza pomiarem czasu (`proba_from_votes`) | [[measure#measure_forest]] (kolumny `y_proba`, `proba_classes`) |
| metadane przebiegu (tożsamość + pochodzenie) | [[run#run_metadata]] przed treningiem | `--resume` ([[storage#StoredRuns]]) i kolumny przebiegu wierszy |
| surowe wiersze | [[measure#measure_forest]] + metadane przebiegu | [[storage#add]] → [[storage#store_runs]] → plik `.parquet` |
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
  SequentialPruning <|-- SoftmaxStop
  Hyper <|-- Own
  RegressionMethod <|-- SklearnRFReg
  RegressionMethod <|-- FullAveraging
  RegressionMethod <|-- SequentialRegression
  SequentialRegression <|-- GleeRegression
  SequentialRegression <|-- OwnRegression
```

Notatki: [[base]], [[reference]], [[ib_pruning]], [[hyper]], [[glee]], [[margin]], [[own]],
[[regression]], [[calibration]], [[own_regression]], [[archive]] (metody wycofane).
