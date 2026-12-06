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
python -m analysis.report
```
```powershell
python -m analysis.report data/results/agreement/binary.parquet data/results/agreement/regression.parquet --target 0.98 --alpha 0.05 --eps 0.01
```

Bez plików: te z `data/results/agreement/{binary,multiclass,regression}.parquet`, które
istnieją (configi `configs/agreement/<zadanie>/all.toml`); bez żadnego kończy się
komunikatem. Pliki czytane są przebieg po przebiegu ([[evaluation#load_metrics]]), więc ich
rozmiar nie ogranicza pamięci.
Zbiory klasyfikacyjne i regresyjne mogą być w jednym wywołaniu (kilka plików); grupa
zbioru wynika z `task` i `l`. Starsze pliki (podział train/test, bez `fold`) też działają.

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
| `--eq-margin` | `0.005` | margines równoważności TOST dla accuracy i balanced accuracy (±0,5 pp) |
| `--no-plots` | – | bez plików PNG |

## Protokół
- jakość, zgodność i McNemar w scenariuszu `batch` (cały zbiór testowy);
  przyspieszenie i czas na próbkę w `--speed-mode`;
- metryki opisowe osobno dla grup `binary`, `multiclass`, `regression`;
  testy osobno dla klasyfikacji (binarne + wieloklasowe) i regresji (WF-07);
- z `--target`: progi kalibrowane na części walidacyjnej ([[evaluation#calibrate]]),
  testy na pozostałej części; bez `--target` testy na metodach z pliku wyników;
- testy z [[stat_tests]]; kontrola = pełny zespół (`full_voting` / `full_averaging`);
- **w obrębie zbioru** (jednostka: przejście = wszystkie foldy seeda, każda próbka raz):
  McNemar metoda vs pełny zespół (Holm w obrębie metody i powtórzenia), test gwarancji
  `agree >= pi` (dokładny dwumianowy, Holm w obrębie metody), TOST accuracy i balanced
  accuracy w ±`--eq-margin` (per zbiór z poprawką Nadeau–Bengio, łącznie po zbiorach);
- **między zbiorami** (jednostka: zbiór, mediana po przebiegach): test główny Wilcoxon
  każdej metody z kontrolą (Holm po k − 1) i ostrzeżenie o mocy, gdy przy N zbiorach nie
  może odrzucić H0; Friedman (decyzja z F Imana–Davenporta) z post-hoc rang względem
  kontroli i Nemenyim (oba tylko po odrzuceniu H0 przez Friedmana); Wilcoxon wszystkich
  par tylko w CSV. Metody bez wyników na którymś zbiorze (np. warianty „full” na 4+
  klasach) wypadają z Friedmana z komunikatem;
- metryki testów między zbiorami: `speedup_vs_full` (`--speed-mode`, log-iloraz)
  i `balanced_accuracy` / `r2` (batch) — z kontrolą; `agree_full` (batch) — bez kontroli,
  bo dla niej to zawsze 1;
- **bez powtórzeń pomiaru** (`n_repeats = 1` we wszystkich wierszach grupy, configi
  `configs/agreement/`): pojedynczy pomiar czasu to szum, więc raport pomija `time_s`,
  `ms_per_sample`, `speedup_*` (tabele kosztu, tabela zbiorcza, `overhead`) z notatką,
  a kosztem jest `trees_frac`: w testach między zbiorami zamiast `speedup_vs_full`
  (mniejsza = lepsza, log-iloraz, bez kontroli — dla niej zawsze 1), na wykresie
  kompromisu `tree_speedup = 1 / trees_frac`;
- **warianty lasu** (`class_weight`, [[Konfiguracja#Zasady]]): zbiór z lasem z wagami ma
  w `ds` dopisek (`imbalanced class_weight=balanced`) i jest w tabelach opisowych, ale testy
  między zbiorami i w obrębie zbioru biorą tylko las bez wag (wariant tego samego zbioru nie
  jest niezależną jednostką). Porównanie wariantów: tabela `class_weight_variants`.

## Pliki wyniku
| Plik | Zawartość |
|---|---|
| `report.md` | wszystkie tabele zbiorcze i wyniki testów, odnośniki do wykresów |
| `summary_<grupa>.{csv,md,tex}` | tabela zbiorcza metod: mediany jakości, zgodności, liczby drzew, czasu na próbkę (+ IQR) i przyspieszeń vs pełny zespół i vs `rf_sklearn` |
| `tests_<zadanie>.{csv,md,tex}` | tabela zbiorcza testów per metoda: zbiory z odrzuceniem McNemara w każdym powtórzeniu, naruszenia `pi` / przejścia, werdykty TOST, werdykt Wilcoxona z kontrolą, średnie rangi Friedmana |
| `quality_<grupa>.csv` | jakość: mediana, IQR, std, min, max po przebiegach |
| `cost_<grupa>_<scenariusz>.csv` | koszt i zgodność: jw. (czas, ms/próbkę, drzewa, przyspieszenia, `agree_*`) |
| `metrics_<grupa>_by_dataset.csv` | każda metryka per (scenariusz, zbiór, metoda): mediana, IQR, std, min, max po przebiegach |
| `by_dataset_*.csv` | wybrane metryki w układzie metoda × zbiór |
| `metrics_runs.csv` | metryki każdego przebiegu (zbiór, seed, fold, scenariusz, metoda) |
| `overhead.csv` | NF-03: czas pełnego zespołu / `rf_sklearn` per przebieg (mediana, min, max, ile > 1,2×); od 2026-12-02 `rf_sklearn` to soft voting na `FastTree` ([[reference#SklearnRF]]) |
| `calibration_<zadanie>.csv` | kalibracja: udział przebiegów z osiągniętą zgodnością, wybierane progi |
| `mcnemar_<zadanie>.csv` | McNemar per (metoda, zbiór, seed) |
| `pi_guarantee_<zadanie>.csv`, `pi_guarantee_<zadanie>_passes.csv` | test gwarancji `pi` per metoda i per przejście |
| `tost_<zadanie>.csv`, `tost_<zadanie>_<metryka>_by_dataset.csv` | TOST łącznie i per zbiór |
| `wilcoxon_control_<zadanie>.csv`, `wilcoxon_pairs_<zadanie>.csv` | Wilcoxon z kontrolą (test główny) i wszystkich par |
| `friedman_*`, `posthoc_control_*`, `nemenyi_*` `.csv` | Friedman (χ², F, CD), post-hoc z kontrolą i Nemenyi: statystyki, p (po korekcie), `reject_H0` |
| `class_weight_variants.csv` | wariant lasu − las bez wag tego samego zbioru w parach przebiegów (seed, fold, las, metoda; batch): mediana i IQR różnicy oraz udział par z różnicą > 0 dla `balanced_accuracy` / `r2`, `agree_full`, `agree_full_minclass`, `trees_frac` |
| `cd_*.png`, `tradeoff_*.png` | diagramy różnic krytycznych, przyspieszenie (bez powtórzeń pomiaru: `1 / trees_frac`) vs zgodność |

Tabele `.tex` używają `booktabs` i `\resizebox` (`graphicx`).

## Ograniczenia danych wejściowych
- **rozrzut czasu**: plik wyników przechowuje medianę z `n_repeats` pomiarów, więc rozrzut
  (IQR, std) jest liczony po przebiegach (seedy × foldy), nie po powtórzeniach pomiaru;
- **average precision**: z rozkładu głosów (`y_proba`, `save_proba = true`); dla plików
  bez niego — z twardych predykcji. `report.md` podaje, ile wierszy miało rozkład
  ([[evaluation#average precision]]);
- **kalibracja**: rodzina z jednym progiem (np. tylko `pi = 0.98`) może tylko osiągnąć
  albo nie osiągnąć zgodności; krzywa wymaga kilku bloków `[[methods]]` z różnym `pi` / `k`.

## Funkcje
- `main(paths, out, alpha, eps, atol, target, val_frac, speed_mode, plots, eq_margin)` — cały raport,
  zwraca obiekt `Report`;
- `descriptive` — WF-05 / WF-06 dla jednej grupy, `statistics` — WF-07 dla jednego zadania
  (`test_metrics` wybiera metryki testów między zbiorami i czy z kontrolą);
- `is_timed(m)` — czy czasy pochodzą z powtórzonych pomiarów (`n_repeats > 1`);
- `variant_table` — tabela `class_weight_variants`;
- `Report.table(name, df, title, md=, latex=)` — CSV, blok w `report.md`, opcjonalnie
  `.md` i `.tex`;
- `to_markdown`, `to_latex` — formatowanie bez dodatkowych zależności (`tabulate`, `jinja2`);
- `cd_diagram`, `tradeoff_plot` — wykresy (matplotlib, backend `Agg` poza Jupyterem).
