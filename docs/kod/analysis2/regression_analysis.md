---
tags: [moduł, analysis2]
źródło: analysis2/regression_analysis/
aliases: [regression_analysis]
---

# regression_analysis — `analysis2/regression_analysis/`

Analiza zgodności dla regresji. Tabele, testy i jednostki są takie jak w [[binary_analysis]]
(kod: [[common]]), a tu są tylko metody i metryki.

```powershell
python -m analysis2.regression_analysis
python -m analysis2.regression_analysis --results data/results/agreement/regression.parquet --trees 501
python -m analysis2.regression_analysis.view
```

Wyniki: `data/results/analysis2/regression/`.

## Ustawienia pliku wyników

Początek `data.py`: `RESULTS`, `TIME_RESULTS`, `TREES`, `PI`, `METHODS`, `PROPOSED`. Teraz
opisują plik testowy `data/results/report/regression_t201.parquet` (1 seed × 2 foldy,
201 drzew, `pi = 0.95`); lasy z 51 drzewami są pomijane. Przy docelowym pliku zmienia się tylko
ta część.

Metody: `GLEEREG` z deltą 0.01 / 0.05 / 0.1, `OWNREG` z `t_oob` 5 / 10 / 20 / 50 i `metoda`
(`own_reg` z `t_oob = 5`, `t_min = 10`). Odniesienie: `OWNREG_toob5_pi95_ds0.05`.

## Metryki

| Metryka | Znaczenie |
|---|---|
| `r2`, `d_r2` | R² w procentach i różnica z pełnym lasem w [pp]; odpowiednik `acc`, `d_acc` |
| `rmse`, `rmse_rel` | RMSE i o ile procent jest większe od RMSE pełnego lasu |
| `agree` | odsetek próbek z `abs(y − y_full) ≤ delta`, czyli dokładnie to, co obiecuje `pi` |
| `dev` | RMSE względem pełnego lasu / odchylenie standardowe celu |
| `wr` | `1 − n_used / T` |

`agree` używa delty danej metody, więc nie porównuje metod o różnych deltach. Dlatego w testach
zamiast `dis` jest `dev`.

Kontrola (2026-12-16): `r2` i `rmse` każdej metody są równe `sklearn.metrics` (różnica < 1e-12).

## Pliki

Jak w [[binary_analysis]] oraz `00_methods.csv` ([[common]]).
