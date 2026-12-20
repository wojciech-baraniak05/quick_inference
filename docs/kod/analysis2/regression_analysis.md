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
opisują `data/results/agreement/regression_t51.parquet` z `configs/agreement/regression/t51.toml`
(5 seedów × 5 foldów, 51 drzew, głębokość 5) przy `pi = 0.95`. Przy innym pliku zmienia się tylko
ta część; `PI = 98` bierze warianty `pi = 0.98` z tego samego pliku.

Metody: `GLEEREG` z deltą (`delta_std`) 0.05 / 0.1 i `OWNREG` z `t_oob` 5 / 20 / 50 przy obu
deltach, 8 wariantów. Odniesienie: `OWNREG_toob5_pi95_ds0.05`. Czasy (T6) pochodzą z tego samego
pliku, więc to pojedyncze pomiary (`n_repeats = 1`).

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
