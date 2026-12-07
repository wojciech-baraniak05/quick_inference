---
tags: [moduł, analysis, wymagania]
źródło: analysis/evaluation.py
aliases: [evaluation.py]
---

# evaluation — `analysis/evaluation.py`

Metryki dokumentu wymagań (WF-05, WF-06) i kalibracja progów (warunek WF-07) liczone
z pliku wyników. Używane przez [[report]]; nie zależy od matplotlib. `src` trafia na `sys.path` przez
`analysis/paths.py`, więc korzysta z [[metrics]] (`REF_*`),
[[tradeoff]] (`method_family`) i [[storage]] (`run_columns`).

| Stała | Wartość |
|---|---|
| `QUALITY["classification"]` | `accuracy, balanced_accuracy, precision, recall, f1, avg_precision` |
| `QUALITY["regression"]` | `mse, mae, r2` |
| `COST` | `time_s, ms_per_sample, trees_mean, trees_min, trees_frac, speedup_vs_full, speedup_vs_rf` |
| `AGREE` | `agree_full, agree_full_minclass, agree_rf, agree_delta` |
| `GROUPS`, `TEST_GROUPS` | grupy opisowe i grupy testów (`classification` = binary + multiclass) |

## load_results
Pliki złączone w jedną tabelę (całe, z tablicami) przez [[#prepare]]. Do dużych plików:
[[#load_metrics]].

## prepare / varying_settings / dataset_labels
`prepare(raw, varying)` dodaje kolumny `group` (`binary` / `multiclass` / `regression`)
i `ds` (nazwa zbioru z dopiskiem ustawienia, gdy w plikach są dwa warianty zbioru, np. dwa
`max_depth`); starsze pliki bez `folds` / `fold` (podział train/test) dostają `0`.
`varying_settings` wybiera kolumny przebiegu zmieniające się w obrębie zbioru — bez `fold`,
`n_test`, `n_train`, `n_online` (różnią się o ±1 między foldami) i `train_set` (dzieli
metody, nie zbiory). Kolumny `VARIANT_COLS` (`class_weight`) dopisuje się tylko przy wartości
innej niż domyślna: zbiór z lasem bez wag zostaje pod swoją nazwą. `default_variant(m)`:
maska wierszy lasu bez wag (testy między zbiorami w [[report]]).

## load_metrics
```python
def load_metrics(paths, eps=0.01, atol=0.0, target=None, val_frac=0.5) -> Metrics
```
[[#run_metrics]] (a przy `target` [[#calibrate]] + `run_metrics`) liczone **przebieg po
przebiegu** ([[storage#iter_runs]]): w pamięci jest jeden przebieg z tablicami i małe
tabele metryk. Najpierw, dla całych plików i bez tablic ([[storage#read_identity]]):
`varying_settings` (etykiety `ds`), `family_labels` (numeracja rodzin `~2`, `~3` zależy od
kolejności, więc liczona raz) i klasy zbiorów (`class_info` z `y_true` / `y_pred` wierszy
odniesień, czytanych filtrem Parquet). Wynik `Metrics(m, cal, m_cal)`: metryki, przy
`target` wiersze kalibracji bez tablic i metryki skalibrowanych metod. Wynik jest taki sam
jak `run_metrics(load_results(...))` (sprawdzone na plikach `*_params` i `*_simple`), poza
jednym szczegółem przy `target`: klasa pozytywna zbioru binarnego jest najrzadszą w całych
zbiorach testowych, a nie w częściach ewaluacyjnych — różni się tylko w zbiorach prawie
zrównoważonych ([[Decyzje projektowe#Cele: zgodność i czas]]).

## classification_quality
```python
def classification_quality(C, positive) -> dict
```
Z macierzy pomyłek (`confusion`). Binarna: `positive` = indeks klasy mniejszościowej zbioru
(najrzadsza w `y_true` po wszystkich przebiegach, `class_info`) — precision, recall, F1 i AP
dla tej klasy. Wieloklasowa (`positive=None`): średnie makro jak w scikit-learn
(`zero_division=0`). Zgodność z `sklearn.metrics` sprawdzają testy.

## average precision
- z rozkładu głosów (`y_proba`, [[storage#proba_matrix]]): `proba_average_precision` —
  binarna dla klasy pozytywnej, wieloklasowa makro (jeden kontra reszta) po klasach z
  `y_true`; `average_precision` liczy AP jak `sklearn.metrics.average_precision_score`
  (progi = różne wartości wyniku, remisy razem);
- bez rozkładu (starsze pliki, scenariusz `online`): `average_precision_hard` z twardych
  predykcji, `R · P + (1 − R) · częstość`.

`run_metrics` zapisuje `avg_precision` (z głosów, gdy są), `avg_precision_hard` (zawsze)
i `ap_source` (`votes` / `hard`). Rozkład głosów służy tylko metrykom: benchmark liczy go
poza pomiarem czasu ([[measure#ForestMethods.run]]). `calibrate` przycina też `y_proba` do części
ewaluacyjnej.

## agreement
Klasyfikacja: ta sama klasa. Regresja: `|y − y_full| ≤ eps · |y_full| + atol` (błąd
względny w tolerancji ε z protokołu). Obok `run_metrics` liczy `agree_delta` — zgodność
w tolerancji bezwzględnej `delta` metody (to, co gwarantuje jej kryterium zatrzymania).

## run_metrics
```python
def run_metrics(raw, eps=0.01, atol=0.0, info=None, fam_labels=None) -> DataFrame
```
`info` i `fam_labels`: klasy zbiorów i rodziny metod policzone dla całego pliku, gdy `raw`
to jego część ([[#load_metrics]]); domyślnie z `raw`. Kolumny `n_repeats` i `class_weight`
(jeśli jest) przechodzą z pliku.
Wiersz na (przebieg, scenariusz, metoda): klucz, jakość, `agree_full` / `agree_rf`,
`agree_full_minclass` (klasyfikacja: najmniejsza po klasach pełnego lasu zgodność,
[[#minclass_agreement]]), `trees_min`,
`n_agree`, `n_agree_delta` (regresja: zgodność w tolerancji `delta`, dane testu
gwarancji `pi`), `b` / `c` (rację ma tylko metoda / tylko pełny zespół — dane McNemara),
koszt, przyspieszenia, `folds`, `fold`, `test_size` (do poprawki Nadeau–Bengio w TOST).
Przy dwóch lasach (`train_set`) metody porównuje się z odniesieniem z ich lasu, a w tabeli
zostaje jeden wiersz odniesienia (las `train`).

## passes
```python
def passes(m) -> DataFrame
```
Przejścia: wiersz na (zbiór, seed, scenariusz, metoda) z `n`, `n_agree`, `n_agree_delta`,
`b`, `c` zsumowanymi po foldach, `agree_full = n_agree / n` i `folds_used`. Przy walidacji
krzyżowej przejście obejmuje każdą próbkę zbioru dokładnie raz, więc testy na poziomie
próbek ([[stat_tests]]) nie liczą tej samej próbki kilka razy; przy podziale train/test
przejście = przebieg.

## minclass_agreement
```python
def minclass_agreement(agree, y_ref) -> float
```
Najmniejsza po klasach zgodność wśród próbek, którym odniesienie przypisuje tę klasę.
Gwarancja `pi` w HYPER i metodach własnych jest średnią po próbkach, więc klasa rzadka
może tracić dużo przy `agree_full` bliskim 1.

## calibrate
```python
def calibrate(raw, target, eps=0.01, atol=0.0, val_frac=0.5) -> DataFrame
```
Kalibracja progów metod progowych do zgodności `target`. W każdym przebiegu próbki testowe
dzielą się losowo (`split_mask`, deterministycznie dla seeda, foldu i zbioru; przy
`fold = 0` ziarno jak przed walidacją krzyżową) na część walidacyjną
i ewaluacyjną. Na części walidacyjnej (batch) dla każdej rodziny (`method_family`: ta sama
metoda dla kilku `pi` / `k`) wybierany jest najtańszy próg o zgodności ≥ `target`; gdy
żaden go nie osiąga — najbardziej zgodny (`calib_status = "unreached"`). Wynik ma format
pliku wyników (wejście `run_metrics`): rodzina jako `<rodzina>@<target>`, tablice tylko
z części ewaluacyjnej (także `test_idx`, gdy jest), `time_s` przeskalowane do jej liczby
próbek. Scenariusz online
używa progu z batch.

## spread, per_dataset, overhead
- `spread(m, cols, by)` — mediana, IQR, std, min, max (rozrzut WF-06);
- `per_dataset(m, value)` — tabela zbiór × metoda (mediana po przebiegach), wejście testów
  między zbiorami;
- `overhead(m)` — NF-03: czas pełnego zespołu / `rf_sklearn` per (grupa, scenariusz); od
  2026-12-02 `rf_sklearn` to soft voting na `FastTree`, a nie wywołanie `rf.predict`
  ([[reference#SklearnRF]]).
