---
tags: [moduł, methods, archiwum]
źródło: src/quick_inference/archive.py
aliases: [archive.py, archiwum]
---

# archive — `src/quick_inference/archive.py`

Metody wycofane z benchmarku. Kod zostaje, żeby dało się odtworzyć i porównać stare wyniki
(np. wiersze `IBREG_*` w starych plikach wyników), ale metody nie ma w rejestrze
([[registry]]), w eksportach pakietu ani w configach. Import wprost:

```python
from quick_inference.archive import IBRegression
```

Klasa spoza rejestru dostaje w wynikach `method_type` równy nazwie klasy
([[registry#method_type]]). Powody wycofania: [[Decyzje projektowe#Metody wycofane]].

## IBRegression
Wycofana 2026-12-05 (dawny typ `ib_reg`).
`PREFIX = "IBREG"`. Mnożnik: [[regression#student_multiplier]] z `t_min ≥ 2` — przedział
predykcyjny t-Studenta. `DEFAULT_T_MIN = 10` (konstruktor z `SequentialRegression`):
przy głębokich drzewach 2–4% par drzew daje identyczne wyjście, `S_2 = 0` zatrzymuje próbkę
po 2 drzewach, a kalibracja przy `t_min = 2` daje `pi_adj = 1` (pełny las). Kalibracja: [[regression#_worst_case_pi]]`("student")` (tryb `"normal"`,
`T = 501`, `pi = 0.98`: `pi_adj ≈ 0.991` dla `t_min = 2`, `≈ 0.984` dla `t_min = 10`).

Do 2026-12-14 tę samą regułę dawał `OwnRegression(nu0=0, t_min=10)`; od tej zmiany
[[own_regression#OwnRegression]] używa mnożnika GLEE, więc reguła t-Studenta jest już tylko
tutaj (test: `test_rule_by_definition[student]`).
