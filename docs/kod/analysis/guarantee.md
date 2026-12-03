---
tags: [moduł, analysis]
źródło: analysis/guarantee.py
aliases: [guarantee.py]
---

# guarantee — `analysis/guarantee.py`

Niezależna analiza pliku zgodności (binarnego): czy gwarancja `agree_full >= pi` zachodzi.
Napisana bez korzystania z reszty `analysis/` (tylko czytniki [[storage]]: `iter_runs`,
`proba_matrix`) i z własnymi testami, choć zwykle wszystkie testy są w [[stat_tests]]. To
celowe: moduł jest kontrolą krzyżową [[report]], więc nie może dzielić z nim kodu.

```powershell
python -m analysis.guarantee
python -m analysis.guarantee --results data/results/agreement/binary.parquet --alpha 0.05
```

Domyślnie czyta `data/results/agreement/binary.parquet` i, jeśli istnieje,
`binary_margins.parquet` ([[Konfiguracja]]: `configs/agreement/binary/margins.toml`). Pliki
CSV (`cells`, `summary`, `cost_ranks`, `cost_wilcoxon`, `margins`) zapisuje w
`data/results/report/guarantee/`.

## Co liczy

1. **Gwarancja (część potwierdzająca).** Jednostką jest przebieg, czyli las (25 na zbiór),
   a nie próbka: próbki jednego przebiegu dzielą las, a każda próbka jest testowana raz na
   seed. `corrected_t` to test t Nadeau–Bengio (wariancja × `1/J + n_test/n_train`). Gdy
   wariancja między przebiegami jest zerowa, błąd standardowy ma dolne ograniczenie z samego
   losowania próbek.
   - `p_holds`: H0 `agree <= pi`. Metoda dotrzymuje gwarancji (`holds_all`), gdy H0 jest
     odrzucona na **każdym** z 19 zbiorów lasu domyślnego. To test przecięcia-sumy (IUT),
     więc poprawka na wielokrotność nie jest potrzebna. Wniosek dotyczy tylko tych zbiorów.
   - `p_violation`: H0 `agree >= pi`, z poprawką Holma po zbiorach (szukanie naruszeń).
   - Obok tych testów raportuje zgodność wśród próbek zatrzymanych wcześnie
     (`n_used < T`) i udział takich próbek.
2. **Koszt (eksploracyjnie).** Liczy `n_used / T` dla wariantów domyślnych rodzin przy
   `pi = 0.98` (`FAMILY_DEFAULTS`): test Friedmana na 19 zbiorach, potem Wilcoxon OWN kontra
   każda rodzina z poprawką Holma.
3. **Odniesienia.** Liczy niezgodność `rf_sklearn` (głosowanie miękkie) z `full_voting`
   oraz zgodność na klasie mniejszościowej (`imbalanced`, `rare_event`).
4. **Marginesy.** Liczy zgodność w przedziałach marginesu pełnego lasu `|głosy_1 - głosy_0|`,
   łącząc plik po kluczu lasu i `test_idx`. Przy łączeniu sprawdza, czy argmax głosów zgadza
   się z zapisanym `y_pred` metody `full_voting`.

## Zastrzeżenia

- `GLEE_pi98_soft_rand` głosuje miękko, ale tu jest porównywany z twardym `full_voting`.
  Jego „naruszenia” na `eeg_eye_state` i `hard_nonlinear` pokrywają się z niezgodnością
  głosowania miękkiego z twardym (3,2% i 4,4%). Dla niego odniesieniem powinien być
  `rf_sklearn`.
- Metody bez `pi` (`MARGIN_k*`, `MARGINWC_k2_norm`) nie są testowane.
