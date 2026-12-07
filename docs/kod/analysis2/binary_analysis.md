---
tags: [moduł, analysis2]
źródło: analysis2/binary_analysis/
aliases: [analysis2, binary_analysis]
---

# binary_analysis — `analysis2/binary_analysis/`

Druga, niezależna analiza pliku zgodności dla klasyfikacji binarnej
(`data/results/agreement/binary.parquet`, [[Konfiguracja]]: `configs/agreement/binary/all.toml`).
Nie importuje niczego z `analysis/`. Kod jest napisany od nowa, z czytelnością przed
szybkością. Z reszty repozytorium bierze tylko czytnik [[storage]] (`iter_runs`), katalogi
[[paths]] i opis zbiorów syntetycznych z `data/generated/manifest.csv` ([[generate]]).
Wynikiem są wyłącznie pliki CSV: bez raportu i bez zapisanych wykresów.

```powershell
python -m analysis2.binary_analysis
python -m analysis2.binary_analysis --rebuild --target 0.98 --alpha 0.05
python -m analysis2.binary_analysis.view
```

Wyniki trafiają do `data/results/analysis2/binary/`. Liczniki z pliku wyników (jedno
przejście, ok. 45 s) są w `cache/counts.parquet`. Kolejne uruchomienia biorą je stamtąd,
chyba że plik wyników jest nowszy albo podano `--rebuild`. `view.py` to notatnik (`# %%`),
który czyta pliki CSV i pokazuje tabele oraz wykresy (diagramy rang z CD, WR a ΔAcc
wariantów z WR ≥ 95% (`WR_MIN`), mapę ciepła zbiorów syntetycznych). Na początku ma słownik
skrótów, a przed każdą sekcją opis „Co badamy”.

## Moduły

| Plik | Rola |
|---|---|
| `data.py` | rodziny i warianty metod, właściwości zbiorów, liczniki z pliku wyników (las po lesie, cache), metryki przebiegów |
| `stats.py` | Holm, przedział t Nadeau–Bengio, BCa, przedział t, CD Nemenyiego, korelacja rangowo-dwuseryjna |
| `tables.py` | każda tabela wyników (opis niżej) |
| `__main__.py` | kolejność kroków i zapis CSV w czytelnych jednostkach |
| `view.py` | notatnik do przeglądania wyników |

## Jednostki i oznaczenia

- **Komórka** to (zbiór, `class_weight`): 19 zbiorów (8 syntetycznych i 11 rzeczywistych),
  a `imbalanced` i `rare_event` mają drugi las z `class_weight = "balanced"`, czyli razem
  21 komórek.
- **Przebieg** to (seed, fold): 25 na komórkę. Warianty `*_val` mają las `train_no_val`
  i są porównywane z `full_voting` tego samego lasu.
- Rodzina to `method_type`: IB, HYPER, GLEE, MARGIN, MARGIN_PI, MARGIN_WC, OWN.
  `param_name` / `param_value` to opcje, którymi wariant różni się od wariantu domyślnego
  rodziny.
- `wr = 1 − n_used / T` (work reduction), `d_acc = acc − acc_full`, `dis = 1 − agree`.
- W plikach CSV odsetki mają dopisek `[%]`, różnice `[pp]`, a p-wartości są
  niezaokrąglone.
- Testy między zbiorami biorą tylko las domyślny i są liczone osobno dla zbiorów
  syntetycznych, rzeczywistych i wszystkich.

## Pliki

| Plik | Zawartość |
|---|---|
| `00_totals.csv`, `00_counts.csv`, `00_sanity.csv` | ile analizujemy, przebiegi wobec oczekiwanych (`missing`), kontrole poprawności |
| `T1_datasets.csv` | zbiory: typ, n, p, udział klasy mniejszościowej (`imbalanced` < 0.2), czynniki generowania, jakość pełnego lasu |
| `C_configs.csv` | **widok C**: każdy wariant na każdej komórce, średnie po przebiegach z przedziałami 95%. Metryki nieograniczone i różnice: t z wariancją Nadeau–Bengio `(1/J + n_test/n_train) s²`. `wr`, `dis`: bootstrap BCa przycięty do [0, 1]; ten pomija nakładanie się zbiorów uczących, więc jest raczej za wąski |
| `A_tuned_runs.csv` | **widok A** per przebieg: wariant wybrany na pozostałych 4 foldach seeda (największe `wr` przy `agree ≥ target`; remis → większa zgodność → wariant domyślny; żaden → największa zgodność, `unreached`), metryki na ocenianym foldzie |
| `T2_main.csv` | widok A uśredniony na (rodzina, komórka), z pełnym lasem jako odniesieniem |
| `T3_friedman.csv`, `T3_ranks.csv` | Friedman i średnie rangi z CD Nemenyiego (dane do diagramów CD) |
| `T3_wilcoxon.csv` | Wilcoxon OWN vs rodzina po zbiorach, Holm, średnia różnica z przedziałem, korelacja rangowo-dwuseryjna, `min_possible_p` |
| `T3_within_dataset.csv`, `T3_wtl.csv` | OWN − rodzina na każdej komórce (Nadeau–Bengio, Holm po komórkach) i liczba wygranych / remisów / porażek |
| `T4_fixed_budget.csv` | **widok B**: największe `wr` przy zgodności ≥ 0.98 / 0.99 i stracie ≤ 0.5 / 1 pp; najlepsze `d_acc` i `dis` wśród wariantów z `wr ≥ 50 / 75%`. Pełny las jest zawsze dostępny, więc wariant `full_voting` znaczy, że żaden wariant rodziny się nie mieści |
| `T5_defaults.csv` | wariant najczęściej wybierany w widoku A i zbiory, na których jego zgodność < target |
| `S4_sensitivity.csv` | każdy wariant uśredniony po zbiorach, odsetek zbiorów spełniających warunki |
| `S4_pi_target.csv` | cel `pi` a obserwowana zgodność na zbiorach |

## Szczegóły implementacji

- Klasa pozytywna (macierz pomyłek, MCC) to klasa mniejszościowa w całym pliku zbioru,
  więc jest ta sama we wszystkich foldach.
- Kontrola „próbki po wszystkich `T` drzewach zgadzają się z pełnym lasem” pomija
  `rf_sklearn` i GLEE z `voting = "soft"`: miękki głos wszystkich drzew może się różnić
  od twardego.
- Kontrola krzyżowa (2026-12-05): zgodność i odsetek drzew w `C_configs.csv` są równe
  wartościom z [[guarantee]] (różnica ≤ 1e-6). Accuracy, balanced accuracy i MCC jednego
  przebiegu zgadzają się z `sklearn.metrics`. Wybór wariantu w widoku A, powtórzony osobnym
  kodem na 300 losowych wierszach, dał 0 rozbieżności.

Uzasadnienie wyborów (LOFO, warunek na zgodność, brak interpolacji, zakres analizy):
[[Decyzje projektowe#Analiza analysis2]].
