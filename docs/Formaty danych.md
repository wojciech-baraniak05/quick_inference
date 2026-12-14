---
tags: [dane, format]
aliases: [Formaty, Plik wyników]
---

# Formaty danych

## Zbiory wejściowe

Każdy plik `.parquet` to jedna tabela:

| Kolumny | Typ | Znaczenie |
|---|---|---|
| `f0, f1, …, f{p-1}` | liczby (float) | cechy |
| `target` | int (klasy) / float (regresja) | etykieta |
| *(opcjonalnie)* inne nazwy, np. `year`, `CO` w `gas_turbine` | dowolny | kolumny dodatkowe |

[[data#load_dataset]] bierze jako cechy **wszystkie kolumny poza `target`** i poza
wymienionymi w `benchmark.drop_columns`; kolumny nieliczbowe zamienia na kody całkowite
(`astype("category").cat.codes`).

> [!warning] Kolumny, które nie są cechami
> W `gas_turbine` kolumny `year` i `CO` nie są cechami (`CO` to drugi cel). Domyślne
> `drop_columns = ["year", "CO"]` je pomija. Własne kolumny dodatkowe trzeba dopisać do tej
> listy, inaczej trafią do cech.

Własny zbiór:

```python
df = pd.DataFrame(X).add_prefix("f")
df["target"] = y
df.to_parquet("data/moje/moj_zbior.parquet", index=False)
```

i `datasets = ["moje"]` w configu.

### Dostępne zbiory

Pełna lista z liczbami wierszy, cech i klas, licencjami (CC BY 4.0) i opisem zmian:
[[Zbiory danych]]. W skrócie:

| Folder | Zawartość |
|---|---|
| `generated/binary`, `generated/multiclass`, `generated/regression` | syntetyczne ([[generate]]), każdy z własnym ziarnem wyliczonym z nazwy i `seed` z configu, więc zbiory nie dzielą wierszy |
| `generated/sanity` | małe i kontrolne (`*_small`, `*_check`): do szybkich sprawdzeń i configów `simple` / `params`, nie do testów statystycznych |
| `real_data/binary`, `real_data/multiclass`, `real_data/regression` | rzeczywiste z UCI ([[download]]), najwyżej 100 000 wierszy (przycięte losowo, w klasyfikacji ze stratyfikacją), klasy zakodowane jako `0..l−1`, klasy < 100 wierszy usunięte; `manifest.csv` obok z atrybucją |

Liczba klas jest istotna dla IB i HYPER ([[Ograniczenia]]). Katalogi danych
(`data/generated`, `data/real_data`, `data/results`, `src/quick_inference/tables`) są zdefiniowane
w jednym miejscu: [[paths]].

## Tablice progów

Plik `src/quick_inference/tables/T{T}_L{l}_pi{pi·100}.npz` ([[Metoda IB pruning]]):

| Klucz | Kształt / typ | Znaczenie |
|---|---|---|
| `prog` | `(T//2+1, T//3+1, …, T//l+1)`, `uint8`/`uint16` | tablica progów; `T+1` = „nie da się przerwać” |
| `T`, `l`, `pi` | skalary | parametry, z którymi ją policzono |
| `time` | float | czas generowania w sekundach |

Indeksem są głosy rywali posortowane malejąco (`t_2 ≥ t_3 ≥ …`), więc `k`-ty rywal ma
najwyżej `T // k` głosów i stąd kształt. Komórki w tym pudełku, które nie są posortowane
albo mają za dużą sumę, mają `T+1` i nigdy nie są czytane, bo głosy zawsze się sortuje
przed odczytem. Starsze pliki mają gęsty kształt `(T+1,) * (l-1)`; `load_table` przycina je
do pudełka, więc działają bez przeliczania. Typ to
najmniejszy typ całkowity mieszczący `T+1`. Klucz `prog` (a nie `threshold`) został ze
starszej wersji, żeby pasowały istniejące pliki.

Generowanie:

```python
from quick_inference import generate_table
generate_table(T=501, l=2, pi=0.95)       # → src/quick_inference/tables/T501_L2_pi95.npz
generate_table(T=501, l=2, pi=0.95, out_dir="moje_tablice")   # inny katalog
```

Tablice są danymi pakietu `quick_inference`, więc instalacja biblioteki (także zwykła,
nie edytowalna) je zawiera.

Czasy: `T=501, l=2` ok. 0,2 s; `T=501, l=3` ok. 83 s. `T` musi być równe `n_estimators`
lasu, a `l` liczbie klas, inaczej `IBPruning.fit` zgłasza błąd. W repozytorium są
tablice dla `T = 501` i 2–4 klas przy `pi` 0,95 / 0,98 / 0,99 / 0,995 oraz kilka
mniejszych (`T201_L5`, `T51_L2`, `T51_L3`).

## Plik wyników

Wszystkie przebiegi są w jednym pliku Parquet `data/<out_file>`, wiersz na (przebieg,
scenariusz, metoda). Plik trzyma **tylko dane surowe**: metryki liczy z niego `analysis/`
([[metrics#compute_metrics]]), więc poprawka albo nowa metryka obejmuje też stare przebiegi.
Szczegóły formatu: [[storage]].

Kolumny są zapisywane w stałej kolejności, w pięciu grupach (`COLUMNS` w [[storage]]):

| Kolumny | Znaczenie |
|---|---|
| **tożsamość przebiegu** | |
| `dataset`, `dataset_path`, `task`, `seed`, `folds`, `fold`, `stratified` | zbiór (nazwa i ścieżka względem `data/`), zadanie, powtórzenie, K walidacji krzyżowej (0: podział train/test), fold (0..K−1; 0 przy podziale train/test), czy podział był stratyfikowany |
| `test_size`, `val_size`, `train_set`, `drop_columns` | faktyczny udział testu (1/K przy walidacji krzyżowej), udział zbioru walidacyjnego, na czym uczono las (`train` / `train_no_val`), kolumny faktycznie pominięte (`""` = żadna) |
| `T`, `max_depth`, `class_weight`, `l`, `n_train`, `n_test`, `n_online`, `n_repeats`, `sklearn_soft_voting` | las (liczba drzew, głębokość, wagi klas: puste = bez wag, także w plikach sprzed tej kolumny; `balanced` / `balanced_subsample`), liczba klas (0 w regresji), liczby próbek, pomiar |
| **metoda** | |
| `mode`, `method` | scenariusz (`batch` / `online`) i metoda (nazwa: etykieta i tożsamość wiersza) |
| `method_type`, `params` | typ metody (klucz `[[methods]].type`, np. `hyper`) i **wszystkie** argumenty jej konstruktora z wartościami domyślnymi jako JSON z posortowanymi kluczami, np. `{"calib": "oob", "n_prior": 1000, "order": "random", "pi": 0.98, …}`; `"{}"` dla `rf_sklearn` i `full_voting` |
| `pi`, `delta` | poziom ufności i tolerancja metody (puste, gdy metoda ich nie ma) |
| **czas** | |
| `time_s` | czas predykcji wszystkich próbek scenariusza (mediana z `n_repeats`) |
| **tablice** (wartość na próbkę; w `online` pierwsze `n_online` próbek) | |
| `y_true`, `y_pred`, `n_used` | prawdziwa etykieta, predykcja, liczba odpytanych drzew |
| `test_idx` | indeksy próbek testowych (wiersze zbioru, `int32`) w kolejności `y_true`. Pozwala sparować predykcje tej samej próbki między przebiegami; przy walidacji krzyżowej foldy jednego seeda pokrywają każdy wiersz dokładnie raz. Poza tożsamością przebiegu (`INDEX_COLS`, [[storage]]) |
| `y_proba`, `proba_classes` | rozkład głosów, spłaszczony wierszami (`n · l`, `float32`), i kolejność jego kolumn (tylko klasyfikacja przy `save_proba = true`; [[storage#proba_matrix]]) |
| **pochodzenie** (nie rozróżnia przebiegów) | |
| `config`, `git_rev`, `finished_at` | plik konfiguracji, commit (`-dirty` przy niezacommitowanych zmianach) i chwila zakończenia pomiaru (ISO, sekundy) |

**Wersja formatu.** Plik ma w metadanych Parquet klucz `qi_format` (obecnie `2`). Benchmark
odmawia dopisania do pliku innej wersji (także pliku bez klucza, czyli formatu 1 sprzed
2026-12-03): trzeba podać nowy `out_file`. Format 1 różnił się nazwami (`forest_data` zamiast
`train_set`, `date` zamiast `finished_at`), miał kolumnę `n_trees` (zawsze równą `T`)
i nie miał stałej kolejności kolumn; starsze pliki formatu 1 nie mają też `folds`, `fold`,
`stratified` i `test_idx`. Analiza czyta oba formaty przez [[storage#read_results]], który
zamienia stare nazwy na nowe; brak `fold` to podział train/test (`fold = 0`).

**Zapis.** Po każdym przebiegu (zbiór, seed, fold, las) jego wiersze trafiają do pliku części
w `<out_file>.parts/`, a na końcu wszystkie części są scalane z plikiem wyników jednym
strumieniowym zapisem przez plik tymczasowy i podmianę ([[storage#store_runs]]): każdy
przebieg to jedna grupa wierszy Parquet, więc analiza czyta plik przebieg po przebiegu
([[storage#iter_runs]]) i jego rozmiar nie ogranicza pamięci. Przerwany benchmark zostawia
policzone przebiegi w częściach; następne uruchomienie z tym samym `out_file` najpierw je
scala. Nowy wiersz zastępuje zapisany wiersz z tymi samymi ustawieniami przebiegu,
scenariuszem i metodą; reszta zostaje. Przebiegi z innymi ustawieniami dopisują się obok,
a metoda dodana później dołącza do zapisanych przebiegów tego samego zbioru, seeda i foldu.
Z `--resume` (`skip_existing`) metody już zapisane nie są liczone ponownie ([[Konfiguracja]]).

### Kolumny metryk

`compute_metrics` zwraca te same wiersze z metrykami zamiast tablic (obok zostają kolumny
przebiegu, `mode`, `method`, `method_type`, `params`, `pi`, `delta` i kolumny pochodzenia).

| Kolumna | Znaczenie |
|---|---|
| `accuracy`, `precision`, `recall`, `f1` | jakość względem prawdziwych etykiet (makro) |
| `agree_rf` | odsetek próbek z tą samą predykcją co `rf_sklearn` (gdy `sklearn_soft_voting = true`) |
| `agree_full` | to samo względem `full_voting` (gdy jest w `[[methods]]`) |
| `agree_full_minclass`, `agree_rf_minclass` | najmniejsza po klasach zgodność z odniesieniem wśród próbek, którym odniesienie daje tę klasę (strata klasy rzadkiej) |
| `time_s`, `ms_per_sample` | łączny czas predykcji; czas na próbkę w ms |
| `speedup_vs_rf`, `speedup_vs_full` | ile razy szybciej niż odniesienie (> 1 = szybciej) |
| `trees_mean`, `trees_median`, `trees_min`, `trees_max` | liczba odpytanych drzew na próbkę |
| `trees_frac` | `trees_mean / T` — jaka część lasu była potrzebna |

Regresja:

| Kolumna | Znaczenie |
|---|---|
| `mae`, `rmse`, `r2` | jakość względem prawdziwych wartości |
| `agree_rf`, `agree_full` | odsetek próbek z predykcją nie dalej niż `delta` metody od `rf_sklearn` / `full_averaging`; dla metod bez `delta` — równych z dokładnością arytmetyki |
| `mad_rf`, `mad_full` | średnia różnica bezwzględna względem odniesienia |
| `maxdiff_rf`, `maxdiff_full` | największa różnica bezwzględna |

Kolumny porównania (`*_rf`, `*_full`) są tylko wtedy, gdy metoda odniesienia jest
w przebiegu: brak kolumny jest bezpieczniejszy niż wartość, która nic nie znaczy.

## Raport strojenia

[[tuning]] zapisuje `data/<out_file>` (`results/tuning/<zadanie>.csv`): wiersz na zbiór,
zastępowany przy ponownym strojeniu tego samego `dataset_path`. Obok leży baza SQLite
Optuny `<out_file>.db` ze wszystkimi trialami (study na zbiór, nazwa = `dataset_path`); da
się ją czytać `optuna.load_study(study_name=..., storage="sqlite:///...")`.

| Kolumna | Znaczenie |
|---|---|
| `dataset`, `dataset_path`, `task`, `metric` | zbiór, zadanie, metryka celu (`f1` klasy 1 / `f1_macro` / `r2`) |
| `n_rows`, `n_rows_used`, `n_features` | wiersze pliku, wiersze po przycięciu do `max_rows`, liczba cech |
| `n_trials`, `n_pruned` | zakończone triale (ukończone + ucięte), w tym ucięte przez pruner |
| `best_trial`, `score_mean`, `score_std` | numer najlepszego trialu, średnia i odchylenie standardowe (ddof = 1) metryki po foldach |
| `default_score` | ta sama walidacja dla domyślnego lasu sklearn (trial 0) |
| `max_depth`, `min_samples_leaf`, `max_features`, `max_samples`, `class_weight` | najlepsze parametry; `none` = brak limitu / wag, `max_features` jako ułamek cech; `class_weight` tylko w klasyfikacji |
| `n_trees`, `folds`, `seed` | ustawienia strojenia |
| `time_s` | łączny czas zakończonych triali, także z przerwanych przebiegów |
