---
tags: [moduł, analysis, statystyka]
źródło: analysis/stat_tests.py
aliases: [stat_tests.py, testy statystyczne]
---

# stat_tests — `analysis/stat_tests.py`

Testy WF-07 w jednym miejscu; używają ich [[report]] i [[binary]]. Każda funkcja zwraca
statystykę testową, p-wartość i decyzję `reject_H0` na poziomie `alpha`. Uzasadnienie
protokołu: [[Decyzje projektowe#Protokół badań: zbiory, podziały, testy]], jak czytać
tabele: [[Badania#Jak czytać testy statystyczne]].

## Jednostki testów

- **Przejście** = wszystkie foldy jednego powtórzenia (zbiór, seed). Przy walidacji
  krzyżowej każda próbka zbioru jest w nim dokładnie raz, więc testy na poziomie próbek
  (McNemar, gwarancja `pi`) sumują `b`, `c`, `n`, `n_agree` po foldach przejścia, ale nie
  po seedach (te same próbki kilka razy zaniżałyby p). Przy podziale train/test przejście
  = przebieg. Sumy po foldach liczy też [[evaluation#passes]].
- **Zbiór** = jednostka testów między metodami (Wilcoxon, Friedman): wartość metody na
  zbiorze to mediana po przebiegach ([[evaluation]] `per_dataset`). Moc zależy od liczby
  zbiorów N, nie seedów.
- **Przebieg** (seed, fold) = para w TOST per zbiór.

Wejście `m` to tabela metryk przebiegów ([[evaluation#run_metrics]]) z kolumnami `ds`,
`seed`, `fold` (brak → 0), `method` i metrykami.

## Funkcje

| Funkcja | Test | Szczegóły |
|---|---|---|
| `holm(p)` | korekta Holma | FWER; `NaN` zostają `NaN` |
| `mcnemar(b, c)` | McNemar | statystyka χ² z poprawką ciągłości, p z dokładnego testu dwumianowego |
| `mcnemar_table(m, ref, alpha)` | McNemar metoda vs pełny zespół per (zbiór, seed) | `b`, `c` zsumowane po foldach, Holm w obrębie (metoda, seed) po zbiorach, kierunek (`method better` / `full better`) |
| `mcnemar_summary(mc)` | podsumowanie McNemara per metoda | `repetitions`, `reject_all` (zbiory z odrzuceniem w każdym powtórzeniu), `full_better_all` |
| `pi_guarantee_table(m, alpha)` | dokładny jednostronny test dwumianowy H0: P(zgodność) >= `pi` | per przejście; klasyfikacja: `n_agree` (ta sama klasa), regresja: `n_agree_delta` (różnica w tolerancji `delta`); Holm w obrębie metody; zwraca (przejścia, metody) z `raw_below`, `violations`, `agree`, `ci_lo`, `ci_hi` (Clopper–Pearson łącznie po zbiorach, najszerszy po powtórzeniach) |
| `tost(d, eps, alpha, test_train_ratio)` | TOST (równoważność w ±`eps`) + dwustronny t | `test_train_ratio = n_test/n_train`: wariancja średniej s²(1/J + n_test/n_train) (poprawka Nadeau–Bengio 2003, df = J − 1) dla przebiegów o nakładających się zbiorach uczących; `None` dla różnic niezależnych. Werdykt: `equivalent` / `better` / `worse` / `inconclusive`; CI 1 − 2α |
| `tost_table(m, ref, metric, eps, alpha)` | TOST różnicy metryki z pełnym zespołem | per zbiór: pary = przebiegi, z poprawką (`test_size` z pliku); łącznie: pary = zbiory (średnia różnica w zbiorze), bez poprawki, `datasets_equiv` |
| `wilcoxon(d)` | Wilcoxon (znakowanych rang) | `zero_method="zsplit"`; same zera → p = 1 |
| `min_wilcoxon_p(n)`, `power_note(n, comparisons, alpha)` | moc | najmniejsze możliwe p przy n zbiorach = 2/2ⁿ; ostrzeżenie, gdy jest >= α / liczba porównań (test nie może odrzucić H0) |
| `wilcoxon_vs_control(piv, control, alpha, higher_better, log)` | **test główny**: każda metoda vs kontrola | po zbiorach, Holm po k − 1; `log=True` dla ilorazów (przyspieszenie, `effect` = mediana metoda / kontrola) |
| `wilcoxon_pairs(piv, alpha, higher_better, log)` | Wilcoxon dla wszystkich par metod | dodatkowy; Holm po wszystkich parach |
| `ranks(piv, higher_better)` | rangi w zbiorach | 1 = najlepsza, remisy: średnia ranga |
| `friedman(piv, higher_better)` | Friedman + F Imana–Davenporta | χ² z poprawką na remisy (jak `scipy.stats.friedmanchisquare`) i F = (N − 1)χ² / (N(k − 1) − χ²); same remisy → p = 1 |
| `critical_difference(k, n, alpha)` | CD Nemenyiego | Demšar (2006) |
| `nemenyi(mean_ranks, n, alpha, omnibus_rejected)` | post-hoc Nemenyi (wszystkie pary) | q = ΔR / √(k(k+1)/6N), p z rozkładu studentyzowanego rozstępu; `reject_H0` tylko gdy Friedman odrzucił H0 |
| `ranks_vs_control(mean_ranks, control, n, alpha, omnibus_rejected)` | post-hoc z kontrolą | z = (R_i − R_0) / SE, p z rozkładu normalnego, Holm po k − 1; tylko po odrzuceniu H0 przez Friedmana |
| `friedman_nemenyi(piv, alpha, higher_better, control)` | Friedman + post-hoc | zbiory z brakami pominięte; decyzja z F (`p_F`); zwraca (wynik z `cd` i `reject_H0`, średnie rangi, pary Nemenyiego, rangi vs kontrola albo `None`) |

Rangi: 1 = najlepsza (`higher_better` wybiera kierunek), remisy dostają średnią rangę.
