---
tags: [moduł, dane]
źródło: src/data_paths.py
aliases: [data_paths.py, katalogi danych]
---

# data_paths — `src/data_paths.py`

Katalogi danych projektu w jednym miejscu. Ścieżki są bezwzględne, liczone od katalogu
głównego repozytorium, więc nie zależą od katalogu roboczego. Moduł nie ma zależności
i niczego nie tworzy na dysku.

| Stała | Katalog | Kto pisze / czyta |
|---|---|---|
| `ROOT` | katalog główny repozytorium | [[config]] (`config.toml`, `QI_CONFIG`) |
| `DATA_DIR` | `data/` | [[data#find_datasets]], [[testing]] (`out_file` jest względem niego) |
| `GENERATED_DIR` | `data/generated/` | `src/data_generate/generate_datasets.py` |
| `REAL_DIR` | `data/real_data/` | `src/data_generate/data_download_real.py` |
| `RESULTS_DIR` | `data/results/` | pliki wyników ([[storage]]), `analysis/binary.py`, [[report]] |
| `REPORT_DIR` | `data/results/report/` | domyślny katalog wyjściowy [[report]] |
| `TABLE_DIR` | `data/tablice/` | tablice progów [[ib_pruning]] (jedyne dane w gicie) |

Skrypty spoza `src/` (`analysis/`) importują go po dodaniu `src` do `sys.path`
(`analysis/paths.py`).
