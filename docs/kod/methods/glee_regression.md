---
tags: [moduł, methods, regresja]
źródło: src/quick_inference/glee_regression.py
aliases: [glee_regression.py]
---

# glee_regression — `src/quick_inference/glee_regression.py`

> Opis metody: [[Metody regresyjne]]

Regresyjny wariant GLEE: wspólna pętla i kalibracja są w [[regression#SequentialRegression]],
ten moduł podaje tylko mnożnik i domyślne `t_min`.

## GleeRegression
`PREFIX = "GLEEREG"`. Mnożnik: [[regression#normal_multiplier]]. `t_min=None` →
[[glee#default_min_votes]] (15/30/45), bo przybliżenie normalne jest słabe dla małych `t`.
Kalibracja: [[regression#_worst_case_pi]]`("normal")` (tryb `"normal"`, `T = 501`, `pi = 0.98`,
`t_min = 15`: `pi_adj ≈ 0.9895`).
