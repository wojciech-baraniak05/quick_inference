---
tags: [moduł, analysis, metryki]
źródło: analysis/metrics.py
aliases: [metrics.py]
---

# metrics — `analysis/metrics.py`

Metryki liczone z pliku wyników ([[storage]]). W pliku są tylko dane surowe, więc zmiana
albo nowa metryka obejmuje też stare przebiegi.

## Stałe
| Nazwa | Wartość |
|---|---|
| `REF_RF` | `"rf_sklearn"` |
| `REF_FULL` | `"full_voting"` (klasyfikacja) |
| `REF_FULL_REG` | `"full_averaging"` (regresja) |
| `REFS` | wszystkie trzy |

## method_metrics
```python
def method_metrics(names, y_true, Y, N, times, T, task, deltas=None) -> pd.DataFrame
```
Tabela metryk **jednego przebiegu w jednym scenariuszu**, wiersz na metodę. Wiersz `i`
macierzy `Y` (predykcje) i `N` (liczby drzew) oraz `times[i]` to metoda `names[i]`.

Odniesienia (`rf` → `rf_sklearn`, `full` → `full_voting` / `full_averaging`) — kolumny
`agree_*` i `speedup_vs_*` powstają tylko dla odniesień obecnych w przebiegu.

| Kolumny | Klasyfikacja | Regresja |
|---|---|---|
| jakość | `accuracy`, `precision`, `recall`, `f1` (macro, `zero_division=0`) | `mae`, `rmse`, `r2` |
| zgodność | `agree_{ref}` = odsetek tej samej klasy; `agree_{ref}_minclass` = najmniejsza po klasach odniesienia | `agree_{ref}` = `|y - y_ref| <= delta` metody (bez `delta`: `np.isclose`), `mad_{ref}`, `maxdiff_{ref}` |
| czas | `time_s`, `ms_per_sample`, `speedup_vs_{ref} = time_ref / time` | to samo |
| koszt | `trees_mean`, `trees_median`, `trees_min`, `trees_max`, `trees_frac = mean / T` | to samo |

## compute_metrics
```python
def compute_metrics(raw: pd.DataFrame) -> pd.DataFrame
```
Metryki dla tabeli z pliku wyników: **te same wiersze**, kolumny tablic (`y_true`,
`y_pred`, `n_used`) i `time_s` zamienione na metryki.
1. Sprawdza obecność kolumn `method, mode, time_s, T, task, y_true, y_pred, n_used`.
2. Grupuje po kolumnach przebiegu ([[storage#run_columns]]) + `mode`.
3. Ta sama metoda dwa razy w grupie → `ValueError` (brakuje kolumn rozróżniających
   przebiegi).
4. Dla grupy: `deltas` z kolumny `delta`, `np.stack` tablic → [[#method_metrics]],
   wynik dołączany po `method`.
5. Zachowuje oryginalny indeks i kolejność wierszy (`.loc[raw.index]`).

Tabelę można zawęzić do części zbiorów / seedów / scenariuszy, ale nie metod — bez
`full_voting` znikają `agree_full` i `speedup_vs_full`.

Używają: [[summary#main]], [[binary]].
