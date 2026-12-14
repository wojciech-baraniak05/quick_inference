---
tags: [moduł, tuning]
źródło: tuning/
aliases: [strojenie, Strojenie hiperparametrów]
---

# tuning — `tuning/`

Bayesowskie strojenie hiperparametrów lasu losowego (Optuna, próbnik TPE) na każdym zbiorze
zadania. Wynikiem jest **tylko raport** CSV z najlepszymi parametrami i ich wynikiem
walidacji krzyżowej: moduł nie zmienia configów benchmarku ani jego lasów. Pakiet jest
w katalogu głównym, nie jest instalowany; z reszty repozytorium bierze tylko [[data]]
(`find_datasets`, `load_dataset`, `can_stratify`, `make_splits`, `dataset_path`), [[paths]]
i `config_path` z [[config]], a z biblioteki tylko `check_choice` i typy.

```powershell
python -m tuning configs/tuning/binary.toml
python -m tuning configs/tuning/multiclass.toml
```

Wymaga `optuna` (`requirements-dev.txt`). Klucze configu: [[Konfiguracja#Strojenie hiperparametrów]],
format raportu: [[Formaty danych#Raport strojenia]], uzasadnienia:
[[Decyzje projektowe#Strojenie hiperparametrów]].

## Przebieg na jednym zbiorze

1. `load_tuning_data`: `load_dataset`, potem przycięcie do `max_rows` wierszy
   (`train_test_split`, w klasyfikacji warstwowo, ziarno `seed`). `check_labels`: dla
   `metric = "f1"` etykiety muszą być `{0, 1}` (F1 liczone dla klasy 1; sklearn na
   etykietach `{1, 2}` policzyłby bez błędu F1 klasy 1, która nie jest pozytywna).
2. Foldy: `make_splits(y, seed, folds)`, stratyfikowane, gdy `can_stratify`; te same dla
   wszystkich triali, więc triale różnią się tylko parametrami.
3. `open_study`: study Optuny w bazie SQLite obok raportu (`<out_file>.db`), nazwa study =
   `dataset_path`. Istniejące study jest wczytywane; jego ustawienia (`seed`, `metric`,
   `n_trees`, `folds`, `max_rows`, `drop_columns`) są zapisane w atrybucie
   `config` i muszą się zgadzać z configiem, inaczej `ValueError`.
4. `enqueue_default`: pierwszy trial to domyślny las sklearn (`default_params`, atrybut
   `default`), więc raport zawsze ma wynik odniesienia (`default_score`), a najlepszy wynik
   nie jest od niego gorszy. Domyślny trial przerwany w trakcie (`RUNNING` w bazie) jest
   kolejkowany ponownie, dlatego nie `enqueue_trial(skip_if_exists=True)`.
5. `study.optimize` do `n_trials` zakończonych triali (ukończone + ucięte), wliczając triale
   z poprzednich przebiegów.
6. Wiersz raportu z najlepszego trialu (`report_row`); `__main__` zapisuje go do CSV od
   razu, zastępując wiersz tego samego `dataset_path`.

Trial (`cv_objective`): `RandomForestClassifier` / `RandomForestRegressor` z `n_trees`
drzewami, parametrami trialu, `random_state = seed` i `n_jobs = -1`, uczony na każdym
foldzie, oceniany scorerem sklearn o nazwie `metric` (`get_scorer`); wynik trialu to
średnia po foldach. Argumenty lasu trialu są w `user_attrs["forest_params"]`, wyniki foldów
w `user_attrs["fold_scores"]`; raport bierze jedne i drugie z najlepszego trialu. Po każdym foldzie średnia dotąd trafia do
`MedianPruner(n_startup_trials = 10)`: trial gorszy od mediany poprzednich na tym samym
kroku jest przerywany (`PRUNED`) i nie może zostać najlepszym.

## Przestrzeń (`space.py`)

| Parametr | Rozkład |
|---|---|
| `max_depth` | warunkowy: `depth_limited` ∈ {True, False}; True → int 2..40 (log), False → `None` |
| `min_samples_leaf` | int 1..50 (log) |
| `max_features` | ułamek cech, float 0.05..1.0 (log) |
| `max_samples` | float 0.1..1.0 (`bootstrap = True`) |
| `class_weight` | `None`, `"balanced"`, `"balanced_subsample"` (tylko klasyfikacja) |

`n_estimators` nie jest strojony (`n_trees` z configu, 501). Próbnik:
`TPESampler(seed, multivariate=True, group=True, constant_liar=False)`; `group` obsługuje
warunkowy `max_depth`.

### `suggest_params(trial, task) -> dict`
Argumenty lasu dla trialu. Parametry Optuny (`trial.params`, z `depth_limited`) to inne
kodowanie, więc `cv_objective` zapisuje w trialu gotowe argumenty lasu i nic ich nie dekoduje.

### `default_params(task, n_features) -> dict`
Domyślny las sklearn w parametrach przestrzeni (do `enqueue_trial`): `max_features = "sqrt"`
w klasyfikacji to ułamek √p / p (sklearn bierze `int(ułamek · p)` = `int(√p)` cech, tyle samo
co dla `"sqrt"`; przy p > 400 ułamek jest przycinany do 0,05), w regresji 1,0;
`max_samples = None` to 1,0.

## `config.py`

`load_tuning_config(path) -> TuningConfig` (zamrożona dataclass). Sprawdza: `metric` ∈
{`f1`, `f1_macro`, `r2`} (nazwy scorerów sklearn), `out_file` z rozszerzeniem `.csv`,
`folds ≥ 2`, `seed ≥ 0`, dodatnie `n_trees`, `n_trials`, `max_rows`. Zadanie nie jest kluczem
configu: `task` to właściwość wyznaczona z metryki (`METRIC_TASK`: F1 → klasyfikacja,
`r2` → regresja). `out_path` i `storage_path` to ścieżki raportu i bazy względem `data/`;
`identity()` to ustawienia zapisywane w study.

## `search.py`

| Funkcja | Rola |
|---|---|
| `load_tuning_data(path, cfg)` | `(X, y, n_rows)`, przycięcie do `max_rows` |
| `check_labels(path, cfg, y)` | etykiety `{0, 1}` dla `metric = "f1"` |
| `make_forest(task, n_trees, params, seed)` | las sklearn trialu |
| `cv_objective(trial, X, y, splits, cfg)` | wynik trialu (`get_scorer(metric)`), raportowanie do prunera, `user_attrs` `forest_params` i `fold_scores` |
| `open_study(path, cfg)` | study zbioru, kontrola ustawień |
| `enqueue_default(study, cfg, n_features)` | domyślny las jako trial, jeśli study go nie ma |
| `report_row(path, cfg, study, ...)` | wiersz raportu z najlepszego trialu |
| `tune_dataset(path, cfg)` | strojenie do `n_trials`, wiersz raportu i jego wydruk |

## Wznawianie

Każdy zakończony trial jest od razu w bazie SQLite, więc przerwane strojenie (Ctrl+C,
zabity proces) wznawia się od miejsca przerwania przy kolejnym uruchomieniu tego samego
configu: liczone są tylko brakujące triale. Trial przerwany w trakcie zostaje w bazie jako
`RUNNING` i jest pomijany (`constant_liar = False`, więc nie wpływa na próbkowanie).
Zbiór, którego study ma już `n_trials` triali, nie jest liczony, tylko jego wiersz
raportu jest odtwarzany z bazy (koszt to tylko wczytanie zbioru). Większe `n_trials`
dolicza brakujące triale. Nie ma flagi `--resume`: baza już to robi, a pomijanie zbiorów
obecnych w raporcie gubiłoby triale dodane większym `n_trials`. Wznowiony przebieg nie jest
bit w bit taki sam jak
nieprzerwany (próbnik startuje od nowa z tym samym ziarnem), ale każdy trial jest
odtwarzalny z zapisanych parametrów.
