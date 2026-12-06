---
tags: [moduł, benchmark]
źródło: benchmark/modes.py
aliases: [modes.py, scenariusze, Mode]
---

# modes — `benchmark/modes.py`

Scenariusze pomiaru. Osobny moduł, żeby [[config]] sprawdzał klucz `modes` bez importu
warstwy pomiaru ([[measure]]); do 2026-12-03 te definicje były w `runner.py`.

## Scenariusze

- `batch` — cały `X_test` jednym wywołaniem `predict_batch`,
- `online` — każda próbka osobno przez `predict_one` (pierwsze `n_online` próbek);
  pokazuje narzut na pojedyncze wywołanie.

`Mode = Literal["batch", "online"]`, `SUPPORTED_MODES = ("batch", "online")`.

## check_modes
```python
def check_modes(modes: Sequence[str]) -> tuple[Mode, ...]
```
Nieznane scenariusze albo pusta lista → `ValueError`. Zwraca krotkę z typem `Mode`.
Wywoływana w [[config#load_config]] (klucz `modes`), [[measure#measure_forest]]
i [[measure#ForestMethods.run]].
