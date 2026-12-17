---
tags: [index]
aliases: [Index, Mapa dokumentacji]
---

# quick_inference — dokumentacja

Vault Obsidiana z całą dokumentacją projektu. Otwórz folder `docs/` jako vault
(*Open folder as vault*). Notatki kodu mają nazwy modułów, więc link `[[hyper]]` prowadzi
do opisu `src/quick_inference/hyper.py`, a `[[hyper#hyper_table]]` do konkretnej funkcji; opis samej
metody HYPER jest w `[[Metoda HYPER]]`.

Projekt mierzy, jak bardzo można przyspieszyć predykcję lasu losowego, **odpytując tylko
część drzew** (wczesny stop), i jak często taki skrócony wynik zgadza się z pełnym lasem.

Dokumentacja ma trzy poziomy:

1. **Metody** (`docs/metody/`) — *co* metoda robi i *dlaczego*: jak działa, co zmieniają
   parametry, czym różni się od artykułu, czego się spodziewać w wynikach.
2. **Praca z projektem** — konfiguracja, formaty, prowadzenie badań.
3. **Kod** (`docs/kod/`) — notatka na moduł: każda funkcja i klasa oraz sekcja
   „Szczegóły implementacji” (konwencje tablic, wyprowadzenia, nieoczywiste miejsca).

## Metody

| Notatka | `type` | W jednym zdaniu |
|---|---|---|
| [[Przegląd metod]] | — | porównanie wszystkich metod, ich gwarancji i kiedy którą wybrać |
| [[Metoda IB pruning]] | `ib_pruning` | stop, gdy P(lider wygra) ≥ `pi` przy płaskim a priori |
| [[Metoda HYPER]] | `hyper` | jak IB, a priori z danych |
| [[Metoda GLEE]] | `glee` | przedział ufności dla odsetka głosów lidera |
| [[Metoda MARGIN]] | `margin`, `margin_pi`, `margin_wc` | stała liczba najlepszych drzew z rankingu (warianty własne: `margin_pi` — liczba dobrana pod zgodność `pi`, `margin_wc` — z pesymistycznego marginesu) |
| [[Metoda własna OWN]] | `own` | HYPER zmieszany z IB, opcjonalnie + GLEE |
| [[Metoda SOFTMAX]] | `softmax` | softmax głosów z temperaturą kalibrowaną pod zgodność `pi` |
| [[Metody regresyjne]] | `glee_reg`, `own_reg` (`ib_reg` w archiwum) | średnia pełnego lasu w tolerancji `delta` |
| [[Opcje wspólne]] | — | `order`, `multiclass`, `calib` |

## Praca z projektem

- [[Konfiguracja]] — `config.toml`, sekcje i klucze, zbiór walidacyjny, gotowe konfiguracje
- [[Badania]] — typowe eksperymenty, czytanie wyników, batch a online, analiza
- [[Formaty danych]] — zbiory wejściowe, tablice progów, plik wyników, kolumny metryk
- [[Zbiory danych]] — syntetyczne i rzeczywiste (UCI, CC BY 4.0): lista, licencje, zmiany
- [[Architektura]] — warstwy, przepływ danych od `config.toml` do metryk, hierarchia klas
- [[Ograniczenia]] — pułapki (liczba klas, duże zbiory, pomiar czasu, parzyste `T`)
- [[Decyzje projektowe]] — dlaczego kod wygląda tak, a nie inaczej
- [[Dodawanie metody]] — własna metoda krok po kroku
- [[Ściąga]] — „chcę… → zrób…”
- [[Słownik]] — oznaczenia (`T`, `l`, `pi`, `t`, `delta`…) i pojęcia (OOB, calib, order)
- [[Testy]] — co sprawdzają testy w `tests/`
- [[Wymagania]] — które wymagania z dokumentu wymagań (Lab 1) są spełnione i gdzie

## Moduły

### Konfiguracja i uruchomienie
| Notatka | Plik | Rola |
|---|---|---|
| [[config]] | `benchmark/config.py` | wczytuje i waliduje `config.toml` |
| [[run]] | `benchmark/run.py` | pętla benchmarku (`python -m benchmark`) |
| [[paths]] | `benchmark/paths.py` | katalogi danych (`data/...`) w jednym miejscu |
| [[methods]] | `benchmark/methods.py` | metody według configu (`[[methods]]`, `rf_sklearn`) i podział między lasy |

### Metody inferencji (`src/quick_inference/`)
| Notatka | Plik | Rola |
|---|---|---|
| [[base]] | `base.py` | klasy bazowe, kolejność drzew i pętle wczesnego stopu |
| [[types]] | `types.py` | aliasy typów (`Features`, `Task`, `Forest`, …) |
| [[params]] | `params.py` | walidacja parametrów konstruktorów, przyrostki nazw |
| [[trees]] | `trees.py` | `FastTree` / `FastRegTree`: drzewa bez narzutu scikit-learn |
| [[memo]] | `memo.py` | `forest_memo`: wyniki liczone raz na las |
| [[registry]] | `registry.py` | rejestr metod: typ → klasa, budowa metody ze słownika |
| [[reference]] | `reference.py` | odniesienia: `rf_sklearn`, `full_voting`, `full_averaging` |
| [[ib_pruning]] | `ib_pruning.py` | statystyczny IB pruning + generowanie tablic progów |
| [[hyper]] | `hyper.py` | HYPER: IB pruning z a priori z danych |
| [[glee]] | `glee.py` | GLEE: przedział ufności dla odsetka głosów lidera |
| [[margin]] | `margin.py` | MARGIN, MARGINPI, MARGINWC: stała liczba drzew z rankingu |
| [[own]] | `own.py` | metoda własna dla klasyfikacji: `Own` |
| [[regression]] | `regression.py` | regresja: mnożniki i wczesny stop (`SequentialRegression`) |
| [[glee_regression]] | `glee_regression.py` | regresyjny GLEE: `GleeRegression` |
| [[calibration]] | `calibration.py` | regresja: kalibracja poziomu `pi_adj` (symulacja ścieżek) |
| [[own_regression]] | `own_regression.py` | metoda własna dla regresji: `OwnRegression` |
| [[archive]] | `archive.py` | metody wycofane z benchmarku (`IBRegression`) |
| [[calib_data]] | `calib_data.py` | dane kalibracji: predykcje out-of-bag albo na zbiorze walidacyjnym |

### Benchmark (`benchmark/`)
| Notatka | Plik | Rola |
|---|---|---|
| [[data]] | `data.py` | szukanie i wczytywanie zbiorów, trening lasu |
| [[modes]] | `modes.py` | scenariusze `batch` / `online` (`Mode`, `check_modes`) |
| [[measure]] | `measure.py` | metody jednego lasu i pomiar czasu (`ForestMethods`), jeden las × jeden zbiór testowy → wiersze wyników (`measure_forest`) |
| [[storage]] | `storage.py` | format pliku wyników (kolumny, wersja), zapis części i strumieniowe scalanie (`BenchmarkSuite`, `store_runs`), odczyt (`read_results`, przebieg po przebiegu: `iter_runs`) |

### Analiza (`analysis/`)
| Notatka | Plik | Rola |
|---|---|---|
| [[metrics]] | `analysis/metrics.py` | metryki z surowych wyników |
| [[summary]] | `analysis/summary.py` | podsumowanie w konsoli, kontrola `agree_full >= pi` |
| [[tradeoff]] | `analysis/tradeoff.py` | koszt metod przy tej samej zgodności (krzywe po `pi` / `k`) |
| [[binary]] | `analysis/binary.py` | pełna analiza klasyfikacji binarnej, testy statystyczne |
| [[report]] | `analysis/report.py` | raport WF-05–WF-07 dla wszystkich zadań, tabele zbiorcze w katalogu wyników |
| [[evaluation]] | `analysis/evaluation.py` | metryki jakości, kosztu i zgodności, kalibracja progów |
| [[guarantee]] | `analysis/guarantee.py` | niezależna kontrola gwarancji `agree_full >= pi` (IUT po zbiorach, Nadeau–Bengio), koszt, marginesy głosowania |
| [[stat_tests]] | `analysis/stat_tests.py` | wszystkie testy: McNemar i gwarancja `pi` per przejście, TOST (Nadeau–Bengio), Wilcoxon z kontrolą i par, Friedman (F Imana–Davenporta) + post-hoc, Holm |

### Analiza niezależna (`analysis2/`)
| Notatka | Plik | Rola |
|---|---|---|
| [[binary_analysis]] | `analysis2/binary_analysis/` | zgodność binarna od nowa (bez kodu `analysis/`): 12 wariantów, testy rangowe, czasy, pliki CSV + notatnik `view.py` |
| [[multiclass_analysis]] | `analysis2/multiclass_analysis/` | to samo dla klasyfikacji wieloklasowej (macro-F1, wieloklasowe MCC) |
| [[regression_analysis]] | `analysis2/regression_analysis/` | to samo dla regresji (R², odsetek próbek w granicach delta, odchylenie od pełnego lasu) |
| [[common]] | `analysis2/common/` | wspólne testy, tabele, cache, zapis CSV i wykresy |

### Strojenie (`tuning/`)
| Notatka | Plik | Rola |
|---|---|---|
| [[tuning]] | `tuning/` | bayesowskie strojenie hiperparametrów lasu (Optuna, TPE, 3-fold CV) na każdym zbiorze, raport CSV |

### Dane (`data_generate/`)
| Notatka | Plik | Rola |
|---|---|---|
| [[generate]] | `generate.py` | syntetyczne zbiory do `data/generated/` (małe i kontrolne w `sanity/`), `manifest.csv` |
| [[download]] | `download.py` | zbiory UCI (CC BY 4.0) do `data/real_data/`, `manifest.csv` z atrybucją |

## Poza vaultem

- `README.md` (katalog główny) — krótki opis, instalacja, szybki start
- `CHANGELOG.md` (katalog główny) — historia zmian (EN)
- `docs/lab3/` — dokument modelowania (LaTeX)
