---
tags: [moduł, analysis, statystyka, wymagania]
źródło: analysis/report.py
aliases: [report.py, raport porównania metod]
---

# report — `analysis/report.py`

Raport porównania metod według dokumentu wymagań: metryki jakości (WF-05), kosztu
i wierności (WF-06), kalibracja progów i testy statystyczne (WF-07), tabele zbiorcze
zapisane w katalogu wyników. Metryki liczy [[evaluation]], testy [[stat_tests]].

```powershell
python analysis/report.py
```
```powershell
python analysis/report.py data/results/classification_all.parquet data/results/regression.parquet --target 0.98 --alpha 0.05 --eps 0.01
```

Bez plików: `data/results/classification_all.parquet` i, jeśli istnieje,
`data/results/regression.parquet`. Zbiory klasyfikacyjne i regresyjne mogą być w jednym
wywołaniu (kilka plików); grupa zbioru wynika z `task` i `l`.

## Parametry
| Opcja | Domyślnie | Rola |
|---|---|---|
| `--out` | `data/results/report/` | katalog wyników raportu |
| `--alpha` | `0.05` | poziom istotności wszystkich testów (WF-07: „zadany poziom istotności”) |
| `--eps` | `0.01` | regresja: predykcja zgodna z pełnym zespołem, gdy błąd względny ≤ ε (wizja systemu) |
| `--atol` | `0` | regresja: tolerancja bezwzględna dodawana do `eps · |y_full|` (cele bliskie zera) |
| `--target` | brak | zgodność, do której kalibruje się progi metod progowych przed testami |
| `--val-frac` | `0.5` | część zbioru testowego używana do kalibracji progów |
| `--speed-mode` | `online` | scenariusz przyspieszenia i czasu na próbkę (online = predykcja pojedynczej próbki) |
| `--no-plots` | – | bez plików PNG |

## Protokół
- jakość, zgodność i McNemar w scenariuszu `batch` (cały zbiór testowy);
  przyspieszenie i czas na próbkę w `--speed-mode`;
- metryki opisowe osobno dla grup `binary`, `multiclass`, `regression`;
  testy osobno dla klasyfikacji (binarne + wieloklasowe) i regresji (WF-07);
- z `--target`: progi kalibrowane na części walidacyjnej ([[evaluation#calibrate]]),
  testy na pozostałej części; bez `--target` testy na metodach z pliku wyników;
- **McNemar**: każda metoda vs pełny zespół na każdym zbiorze klasyfikacyjnym (`b`, `c`
  zsumowane po seedach), dokładne p, Holm w obrębie metody;
- **Wilcoxon**: wszystkie pary metod po zbiorach (mediana po seedach), Holm po parach;
  przyspieszenie porównywane jako log-iloraz;
- **Friedman + Nemenyi**: wszystkie metody łącznie, bloki = zbiory; metody bez wyników
  na którymś zbiorze (np. warianty „full” na 4+ klasach) są pomijane z komunikatem;
- metryki testów: `speedup_vs_full` (`--speed-mode`) i `agree_full` (batch).

## Pliki wyniku
| Plik | Zawartość |
|---|---|
| `report.md` | wszystkie tabele zbiorcze i wyniki testów, odnośniki do wykresów |
| `summary_<grupa>.{csv,md,tex}` | tabela zbiorcza metod: mediany jakości, zgodności, liczby drzew, czasu na próbkę (+ IQR) i przyspieszeń vs pełny zespół i vs `rf_sklearn` |
| `tests_<zadanie>.{csv,md,tex}` | tabela zbiorcza testów: odrzucenia McNemara / zbiory, istotne wygrane i przegrane Wilcoxona, średnie rangi Friedmana |
| `quality_<grupa>.csv` | jakość: mediana, IQR, std, min, max po przebiegach |
| `cost_<grupa>_<scenariusz>.csv` | koszt i zgodność: jw. (czas, ms/próbkę, drzewa, przyspieszenia, `agree_*`) |
| `metrics_<grupa>_by_dataset.csv` | każda metryka per (scenariusz, zbiór, metoda): mediana, IQR, std, min, max po seedach |
| `by_dataset_*.csv` | wybrane metryki w układzie metoda × zbiór |
| `metrics_runs.csv` | metryki każdego przebiegu (zbiór, seed, scenariusz, metoda) |
| `overhead.csv` | NF-03: czas pełnego zespołu / `rf_sklearn` per przebieg (mediana, min, max, ile > 1,2×); od 2026-12-02 `rf_sklearn` to soft voting na `FastTree` ([[voting#SklearnRF]]) |
| `calibration_<zadanie>.csv` | kalibracja: udział przebiegów z osiągniętą zgodnością, wybierane progi |
| `mcnemar_*`, `wilcoxon_*`, `friedman_*`, `nemenyi_*` `.csv` | statystyki testowe, p-wartości (po korekcie), decyzje `reject_H0` |
| `cd_*.png`, `tradeoff_*.png` | diagramy różnic krytycznych, przyspieszenie vs zgodność |

Tabele `.tex` używają `booktabs` i `\resizebox` (`graphicx`).

## Ograniczenia danych wejściowych
- **rozrzut czasu**: plik wyników przechowuje medianę z `n_repeats` pomiarów, więc rozrzut
  (IQR, std) jest liczony po seedach / przebiegach, nie po powtórzeniach;
- **average precision**: z rozkładu głosów (`y_proba`, `save_proba = true`); dla plików
  bez niego — z twardych predykcji. `report.md` podaje, ile wierszy miało rozkład
  ([[evaluation#average precision]]);
- **kalibracja**: rodzina z jednym progiem (np. tylko `pi = 0.98`) może tylko osiągnąć
  albo nie osiągnąć zgodności; krzywa wymaga kilku bloków `[[methods]]` z różnym `pi` / `k`.

## Funkcje
- `main(paths, out, alpha, eps, atol, target, val_frac, speed_mode, plots)` — cały raport,
  zwraca obiekt `Report`;
- `descriptive` — WF-05 / WF-06 dla jednej grupy, `statistics` — WF-07 dla jednego zadania;
- `Report.table(name, df, title, md=, latex=)` — CSV, blok w `report.md`, opcjonalnie
  `.md` i `.tex`;
- `to_markdown`, `to_latex` — formatowanie bez dodatkowych zależności (`tabulate`, `jinja2`);
- `cd_diagram`, `tradeoff_plot` — wykresy (matplotlib, backend `Agg` poza Jupyterem).
