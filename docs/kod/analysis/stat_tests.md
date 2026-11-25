---
tags: [moduł, analysis, statystyka]
źródło: analysis/stat_tests.py
aliases: [stat_tests.py, testy statystyczne]
---

# stat_tests — `analysis/stat_tests.py`

Testy WF-07. Każda funkcja zwraca statystykę testową, p-wartość i decyzję `reject_H0`
na poziomie `alpha`. Używane przez [[report]].

| Funkcja | Test | Szczegóły |
|---|---|---|
| `holm(p)` | korekta Holma | FWER; `NaN` zostają `NaN` |
| `mcnemar(b, c)` | McNemar | statystyka χ² z poprawką ciągłości, p z dokładnego testu dwumianowego |
| `mcnemar_table(m, ref, alpha)` | McNemar metoda vs pełny zespół per zbiór | `b`, `c` zsumowane po seedach, Holm w obrębie metody, kierunek (`method better` / `full better`) |
| `wilcoxon(d)` | Wilcoxon (znakowanych rang) | `zero_method="zsplit"`; same zera → p = 1 |
| `wilcoxon_pairs(piv, alpha, higher_better, log)` | Wilcoxon dla wszystkich par metod | po zbiorach (wiersze `piv`), Holm po parach; `log=True` dla ilorazów (przyspieszenie), `effect` = mediana a/b albo a−b |
| `friedman(piv, higher_better)` | Friedman | z poprawką na remisy, zgodny ze `scipy.stats.friedmanchisquare`; same remisy → p = 1 |
| `critical_difference(k, n, alpha)` | CD Nemenyiego | Demšar (2006) |
| `nemenyi(mean_ranks, n, alpha)` | post-hoc Nemenyi | q = ΔR / √(k(k+1)/6N), p z rozkładu studentyzowanego rozstępu (sam kontroluje FWER) |
| `friedman_nemenyi(piv, alpha, higher_better)` | Friedman + Nemenyi | zbiory z brakami pominięte; zwraca wynik z `cd`, średnie rangi, pary |

Rangi: 1 = najlepsza (`higher_better` wybiera kierunek), remisy dostają średnią rangę.
