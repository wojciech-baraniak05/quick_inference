---
tags: [index]
aliases: [Index, Mapa dokumentacji]
---

# quick_inference — dokumentacja kodu

Vault Obsidiana opisujący **co robi każda funkcja i klasa** w projekcie. Otwórz folder
`docs/` jako vault (*Open folder as vault*). Notatki mają nazwy modułów, więc link
`[[hyper]]` prowadzi do `src/methods/hyper.py`, a `[[hyper#hyper_table]]` do konkretnej
funkcji.

Projekt mierzy, jak bardzo można przyspieszyć predykcję lasu losowego, **odpytując tylko
część drzew** (wczesny stop), i jak często taki skrócony wynik zgadza się z pełnym lasem.

## Od czego zacząć

- [[Architektura]] — przepływ danych od `config.toml` do pliku wyników i metryk
- [[Słownik]] — oznaczenia (`T`, `l`, `pi`, `t`, `delta`…) i pojęcia (OOB, calib, order)
- [[Testy]] — co sprawdzają testy w `tests/`
- [[Wymagania]] — które wymagania z dokumentu wymagań (Lab 1) są spełnione i gdzie

## Moduły

### Konfiguracja i uruchomienie
| Notatka | Plik | Rola |
|---|---|---|
| [[config]] | `src/config.py` | wczytuje i waliduje `config.toml` |
| [[testing]] | `src/testing.py` | skrypt główny benchmarku |
| [[data_paths]] | `src/data_paths.py` | katalogi danych (`data/...`) w jednym miejscu |

### Metody inferencji (`src/methods/`)
| Notatka | Plik | Rola |
|---|---|---|
| [[base]] | `base.py` | typy, `FastTree`, klasy bazowe i pętle wczesnego stopu |
| [[registry]] | `registry.py` | budowanie metod z bloków `[[methods]]` |
| [[voting]] | `voting.py` | odniesienia: `rf_sklearn`, `full_voting` |
| [[ib_pruning]] | `ib_pruning.py` | statystyczny IB pruning + generowanie tablic progów |
| [[hyper]] | `hyper.py` | HYPER: IB pruning z a priori z danych |
| [[glee]] | `glee.py` | GLEE: przedział ufności dla odsetka głosów lidera |
| [[margin]] | `margin.py` | MARGIN: stała liczba drzew z rankingu |
| [[own]] | `own.py` | metoda własna dla klasyfikacji: `Own` |
| [[regression]] | `regression.py` | regresja: odniesienia, mnożniki i wczesny stop |
| [[calibration]] | `calibration.py` | regresja: kalibracja poziomu `pi_adj` (symulacja ścieżek) |
| [[own_regression]] | `own_regression.py` | metoda własna dla regresji: `OwnRegression` |
| [[oob]] | `oob.py` | predykcje out-of-bag (kalibracja) |
| [[validation]] | `validation.py` | predykcje na zbiorze walidacyjnym (kalibracja) |

### Benchmark (`src/benchmarking/`)
| Notatka | Plik | Rola |
|---|---|---|
| [[data]] | `data.py` | szukanie i wczytywanie zbiorów, trening lasu |
| [[modes]] | `modes.py` | scenariusze `batch` / `online` |
| [[forest_methods]] | `forest_methods.py` | metody jednego lasu, pomiar czasu |
| [[benchmark]] | `benchmark.py` | jeden las × jeden zbiór testowy |
| [[suite]] | `suite.py` | dopisywanie przebiegów do pliku |
| [[storage]] | `storage.py` | format i zapis pliku Parquet |

### Analiza (`analysis/`)
| Notatka | Plik | Rola |
|---|---|---|
| — | `analysis/paths.py` | katalog główny repo, `src` na `sys.path` (moduły importowane płasko: `import metrics`) |
| [[metrics]] | `analysis/metrics.py` | metryki z surowych wyników |
| [[summary]] | `analysis/summary.py` | podsumowanie w konsoli, kontrola `agree_full >= pi` |
| [[tradeoff]] | `analysis/tradeoff.py` | koszt metod przy tej samej zgodności (krzywe po `pi` / `k`) |
| [[binary]] | `analysis/binary.py` | pełna analiza klasyfikacji binarnej, testy statystyczne |
| [[report]] | `analysis/report.py` | raport WF-05–WF-07 dla wszystkich zadań, tabele zbiorcze w katalogu wyników |
| [[evaluation]] | `analysis/evaluation.py` | metryki jakości, kosztu i zgodności, kalibracja progów |
| [[stat_tests]] | `analysis/stat_tests.py` | McNemar, Wilcoxon par, Friedman + Nemenyi, Holm |

### Dane (`src/data_generate/`)
| Notatka | Plik | Rola |
|---|---|---|
| [[generate_datasets]] | `generate_datasets.py` | syntetyczne zbiory do `data/generated/` |
| [[data_download_real]] | `data_download_real.py` | zbiory UCI do `data/real_data/` |

## Inne dokumenty w repozytorium

Poza vaultem (nie są linkowane jako notatki):

- `README.md` — instalacja i uruchamianie (EN)
- `instrukcja.md` — co robi projekt, jak prowadzić badania
- `implementacja.md` — uzasadnienia wzorów i konwencje tablic (rozdziały cytowane w docstringach)
- `data_flow.md` — diagram sekwencji jednego przebiegu
