---
tags: [moduł, dane]
źródło: src/quick_inference/paths.py
aliases: [paths.py, data_paths.py, katalogi danych]
---

# paths — `src/quick_inference/paths.py`

Katalogi danych projektu w jednym miejscu. Ścieżki są bezwzględne, liczone od katalogu
głównego repozytorium (`ROOT` = dwa poziomy nad `src/quick_inference/`), więc nie zależą
od katalogu roboczego. Dlatego pakiet instaluje się w trybie edytowalnym
(`pip install -e .`): zwykła instalacja skopiowałaby go poza repozytorium. Moduł nie ma
zależności i niczego nie tworzy na dysku. Do 2026-12-02: `src/data_paths.py`.

| Stała | Katalog | Kto pisze / czyta |
|---|---|---|
| `ROOT` | katalog główny repozytorium | [[config]] (`config.toml`, ścieżki configów), [[run]] (`git_rev`) |
| `DATA_DIR` | `data/` | [[data#find_datasets]], [[run]] (`out_file` jest względem niego) |
| `GENERATED_DIR` | `data/generated/` | [[generate]] |
| `REAL_DIR` | `data/real_data/` | [[download]] |
| `RESULTS_DIR` | `data/results/` | pliki wyników ([[storage]]), `analysis/binary.py`, [[report]] |
| `REPORT_DIR` | `data/results/report/` | domyślny katalog wyjściowy [[report]] |
| `TABLE_DIR` | `data/tablice/` | tablice progów [[ib_pruning]] (jedyne dane w gicie) |

Skrypty spoza pakietu (`analysis/`, `explore/`) importują go jako
`quick_inference.paths`.
