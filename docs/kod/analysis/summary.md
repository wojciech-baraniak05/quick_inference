---
tags: [moduł, analysis]
źródło: analysis/summary.py
aliases: [summary.py]
---

# summary — `analysis/summary.py`

Podsumowanie pliku wyników w konsoli: średnie po przebiegach (seedy i foldy), kontrola
`agree_full >= pi`
i koszt metod przy tej samej zgodności ([[tradeoff]]).

```powershell
python -m analysis.summary data/results/binary.parquet 0.98 0.99
```
Bez argumentu — `out_file` z [[config]]. Liczby po pliku to zgodności dla
[[#print_at_agreement]] (domyślnie każde `pi` z pliku).

`SUMMARY_COLS` — metryki pokazywane, jeśli są w wynikach: `accuracy, f1, mae, rmse, r2,
agree_rf, agree_full, mad_full, ms_per_sample, speedup_vs_rf, speedup_vs_full,
trees_mean, trees_frac`.

## group_columns
```python
def group_columns(raw) -> list[str]
```
`["dataset", *varying]`, gdzie `varying` to kolumny przebiegu (poza `REPEAT_COLS`:
`dataset`, `seed`, `fold`, `n_test`, `n_train`, `n_online` — liczby próbek różnią się o 1
między foldami), które **zmieniają się w obrębie jakiegoś zbioru** (np. dwa `max_depth`,
dwa `train_set`). Dzięki temu przebiegi o różnych ustawieniach nie są uśredniane razem;
uśrednia się tylko po powtórzeniach (`seed`, `fold`).

## aggregate
```python
def aggregate(m, by=("dataset",), mode="batch", stats=("mean", "std")) -> pd.DataFrame
```
Filtruje scenariusz, grupuje po `[*by, "method"]` i liczy statystyki `SUMMARY_COLS`.
`by=()` → uśrednienie po wszystkim.

## summary
```python
def summary(m, by=("dataset",)) -> None
```
Dla każdego scenariusza drukuje:
1. średnie po przebiegach (nagłówek podaje seedy × foldy) per `by` (zbiór + różniące się
   ustawienia),
2. średnie po wszystkich przebiegach, rozdzielone tylko po ustawieniach (bez `dataset`).

## check_pi
```python
def check_pi(m, by=("dataset",)) -> None
```
Dla metod z `pi`: liczy przebiegi, w których `agree_full < pi`, i drukuje je
(`metoda k/n` + szczegóły z `seed` i `fold`). Bez `full_voting` / `full_averaging`
w wynikach — pomija z komunikatem. To szybka kontrola per przebieg; test statystyczny per
przejście jest w [[stat_tests]] (`pi_guarantee_table`, [[report]], [[binary]] 9.1).

## print_at_agreement
```python
def print_at_agreement(m, targets, by=("dataset",)) -> None
```
Dla każdej zgodności z `targets`: tabela [[tradeoff#at_agreement]] (scenariusz `batch`),
tylko rodziny z co najmniej dwoma punktami krzywej.

## main
```python
def main(path, targets=()) -> None
```
[[metrics#compute_metrics]] przebieg po przebiegu ([[storage#iter_runs]]; w pamięci jeden
przebieg z tablicami) → [[#group_columns]] z kolumn bez tablic ([[storage#read_identity]])
→ wydruk liczby
wierszy i przebiegów → [[#summary]] → [[#check_pi]] → [[#print_at_agreement]]
(`targets` puste → każde `pi` z pliku).
