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

Syntetyczne tworzy [[generate_datasets]] (ziarno `seed` z configu), rzeczywiste pobiera
[[data_download_real]] z repozytorium UCI.

| Zbiór | Klasy | Wiersze |
|---|---|---|
| `generated/binary/*` (warianty: small/large, check, imbalanced, rare event, noisy labels, hard non-linear, collinear/unscaled, outliers, many features) | 2 | 1 000 – 500 000 |
| `multi_check`, `multi_rare_class` | 3 | 100 000 / 200 000 |
| `multi_small`, `multi_imbalanced`, `multi_hard_nonlinear`, `multi_collinear_unscaled`, `multi_outliers` | 4 | 1 000 – 20 000 |
| `multi_large`, `multi_multi_features`, `multi_noisy_labels` | 5 | 20 000 – 500 000 |
| `multi_many_classes` | 20 | 50 000 |
| `real_data/binary/susy` (SUSY) | 2 | **5 000 000** |
| `real_data/multiclass/shuttle` (Statlog Shuttle) | 7 | 58 000 |
| `generated/regression/*` (small/large, check, noisy, collinear, outliers, many features, Friedman #1), `real_data/regression/gas_turbine` (cel `NOX`) | regresja | 1 000 – 500 000; wymagają `task = "regression"` |

Liczba klas jest istotna dla IB i HYPER ([[Ograniczenia]]). Katalogi danych
(`data/generated`, `data/real_data`, `data/results`, `data/tablice`) są zdefiniowane
w jednym miejscu: [[data_paths]].

## Tablice progów

Plik `data/tablice/T{T}_L{l}_pi{pi·100}.npz` ([[Metoda IB pruning]]):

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

Generowanie (z `src/`):

```python
from methods import generate_table
generate_table(T=501, l=2, pi=0.95)       # → data/tablice/T501_L2_pi95.npz
```

Czasy: `T=501, l=2` ok. 0,2 s; `T=501, l=3` ok. 83 s. `T` musi być równe `n_estimators`
lasu, a `l` liczbie klas, inaczej `IBPruning.fit` zgłasza błąd. W repozytorium są
`T501_L2_pi98.npz`, `T501_L3_pi98.npz` i `T51_L2_pi95.npz`.

## Plik wyników

Wszystkie przebiegi są w jednym pliku Parquet `data/<out_file>`, wiersz na (przebieg,
scenariusz, metoda). Plik trzyma **tylko dane surowe**: metryki liczy z niego `analysis/`
([[metrics#compute_metrics]]), więc poprawka albo nowa metryka obejmuje też stare przebiegi.
Szczegóły formatu: [[storage]].

| Kolumny | Znaczenie |
|---|---|
| `dataset`, `seed` | zbiór i powtórzenie |
| `dataset_path`, `task`, `n_trees`, `max_depth`, `test_size`, `val_size`, `drop_columns`, `forest_data`, `n_train`, `sklearn_soft_voting`, `T`, `l`, `n_test`, `n_online`, `n_repeats` | ustawienia przebiegu |
| `config`, `git_rev` | pochodzenie wiersza: plik konfiguracji i commit (`-dirty` przy niezacommitowanych zmianach); nie rozróżniają przebiegów |
| `mode`, `method` | scenariusz (`batch` / `online`) i metoda (nazwa: etykieta i tożsamość wiersza) |
| `method_type`, `params` | typ metody (klucz `[[methods]].type`, np. `hyper`) i **wszystkie** argumenty jej konstruktora z wartościami domyślnymi jako JSON z posortowanymi kluczami, np. `{"calib": "oob", "n_prior": 1000, "order": "random", "pi": 0.98, …}`; `"{}"` dla `rf_sklearn` i `full_voting`. Rozwinięcie do kolumn `p_<parametr>`: [[storage#parse_params / expand_params]]; starsze pliki uzupełnia [[backfill_params]] |
| `pi`, `delta` | poziom ufności i tolerancja metody (puste, gdy metoda ich nie ma) |
| `time_s` | czas predykcji wszystkich próbek scenariusza (mediana z `n_repeats`) |
| `date` | kiedy policzono wiersz |
| `y_true`, `y_pred`, `n_used` | tablice, wartość na próbkę: prawdziwa etykieta, predykcja, liczba odpytanych drzew; w `online` pierwsze `n_online` próbek |
| `y_proba`, `proba_classes` | rozkład głosów (tylko przy `save_proba = true`) |

**Zapis.** Po każdym przebiegu (zbiór, seed, las) jego wiersze trafiają do pliku części
w `<out_file>.parts/`, a na końcu wszystkie części są scalane z plikiem wyników jednym
zapisem przez plik tymczasowy i podmianę ([[suite]]). Przerwany benchmark zostawia
policzone przebiegi w częściach; następne uruchomienie z tym samym `out_file` najpierw je
scala. Nowy wiersz
zastępuje zapisany wiersz z tymi samymi ustawieniami przebiegu, scenariuszem i metodą;
reszta zostaje. Przebiegi z innymi ustawieniami dopisują się obok, a metoda dodana później
dołącza do zapisanych przebiegów tego samego zbioru i seeda. Z `--resume`
(`skip_existing`) metody już zapisane nie są liczone ponownie ([[Konfiguracja]]). Plik
starszej wersji benchmarku nie ma części kolumn przebiegu — nowe wiersze nie zastąpią wtedy
starych, tylko dopiszą się obok (`UserWarning`); lepiej podać nowy `out_file`.

### Kolumny metryk

`compute_metrics` zwraca te same wiersze z metrykami zamiast tablic (obok zostają kolumny
przebiegu, `mode`, `method`, `method_type`, `params`, `pi`, `delta`, `date`).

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
