---
tags: [moduł, dane]
źródło: benchmark/paths.py
aliases: [paths.py, data_paths.py, katalogi danych]
---

# paths — `benchmark/paths.py`

Katalogi danych badań w jednym miejscu. Ścieżki są bezwzględne, liczone od katalogu
głównego repozytorium (`ROOT` = katalog nad `benchmark/`), więc nie zależą od katalogu
roboczego. Moduł nie ma zależności i niczego nie tworzy na dysku. Do 2026-12-02:
`src/data_paths.py`, potem krótko `src/quick_inference/paths.py`.

| Stała | Katalog | Kto pisze / czyta |
|---|---|---|
| `ROOT` | katalog główny repozytorium | [[config]] (`config.toml`, ścieżki configów), [[run]] (`git_rev`) |
| `DATA_DIR` | `data/` | [[data#find_datasets]], [[run]] (`out_file` jest względem niego) |
| `GENERATED_DIR` | `data/generated/` | [[generate]] |
| `REAL_DIR` | `data/real_data/` | [[download]] |
| `RESULTS_DIR` | `data/results/` | pliki wyników ([[storage]]), wejście i wyjście `analysis2` ([[binary_analysis]], [[common]]) |
| `PLOTS_DIR` | `data/plots/` | wykresy do pracy (`analysis2/binary_analysis/tradeoff.py`, [[binary_analysis]]) |

Tablic progów IB tu nie ma: są w bibliotece (`TABLE_DIR` w [[ib_pruning]]). Skrypty
`analysis2/` importują moduł jako `benchmark.paths`.
