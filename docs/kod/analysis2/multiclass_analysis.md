---
tags: [moduł, analysis2]
źródło: analysis2/multiclass_analysis/
aliases: [multiclass_analysis]
---

# multiclass_analysis — `analysis2/multiclass_analysis/`

Analiza zgodności dla klasyfikacji wieloklasowej. Tabele, testy i jednostki są takie jak
w [[binary_analysis]] (kod: [[common]]), a tu są tylko metody i metryki.

```powershell
python -m analysis2.multiclass_analysis
python -m analysis2.multiclass_analysis --results data/results/agreement/multiclass.parquet --trees 501
python -m analysis2.multiclass_analysis.view
```

Wyniki: `data/results/analysis2/multiclass/`.

## Ustawienia pliku wyników

Początek `data.py`: `RESULTS`, `TIME_RESULTS`, `TREES`, `PI`, `METHODS`, `PROPOSED`. Teraz
opisują plik testowy `data/results/report/multiclass_t201.parquet` (1 seed × 2 foldy,
201 drzew, `pi = 0.95`); lasy z 51 drzewami są pomijane. Przy docelowym pliku zmienia się tylko
ta część.

Metody: `HYPER_pi95_top2`, `OWN_lam0.5_pi95_top2` (odniesienie), `GLEE_pi95_rand`, `MARGIN_k0`.
Warianty bez `_top2` liczą rozkład dla wszystkich klas naraz i działają tylko przy kilku
klasach, więc nie mają wyników na wszystkich zbiorach i nie mogą wejść do testów.

## Metryki

- `acc`, `bal_acc` (średnia czułość klas), `macro_f1` (średnie F1 klas), `mcc` (wieloklasowy,
  Gorodkin), wszystkie z macierzy pomyłek; `d_*` = różnica z pełnym lasem.
- `agree`, `dis = 1 − agree`, `wr = 1 − n_used / T` jak w analizie binarnej.
- T1: `n_classes`, `minority_share` = udział najrzadszej klasy (średnia z części testowych).

Kontrola (2026-12-16): `acc`, `bal_acc`, `macro_f1` i `mcc` każdej metody są równe
`sklearn.metrics` na lasach z 201 drzewami i najwyżej 60 000 próbek testowych.

## Pliki

Jak w [[binary_analysis]] oraz `00_methods.csv` ([[common]]).
