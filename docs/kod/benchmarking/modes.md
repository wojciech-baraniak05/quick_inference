---
tags: [moduł, benchmarking]
źródło: src/benchmarking/modes.py
aliases: [modes.py, scenariusze]
---

# modes — `src/benchmarking/modes.py`

Scenariusze benchmarku:
- `batch` — cały `X_test` jednym wywołaniem `predict_batch`,
- `online` — każda próbka osobno przez `predict_one` (pierwsze `n_online` próbek);
  pokazuje narzut na pojedyncze wywołanie.

`Mode = Literal["batch", "online"]`, `SUPPORTED_MODES = ("batch", "online")`.

## check_modes
```python
def check_modes(modes: Sequence[str]) -> tuple[Mode, ...]
```
Nieznane scenariusze albo pusta lista → `ValueError`. Zwraca krotkę z typem `Mode`.
Wywoływana w [[testing]], [[benchmark#run]] i [[forest_methods#run]].
