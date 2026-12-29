---
tags: [moduł, analysis2]
źródło: analysis2/binary_analysis/
aliases: [analysis2, binary_analysis]
---

# binary_analysis — `analysis2/binary_analysis/`

Druga, niezależna analiza pliku zgodności dla klasyfikacji binarnej
(`data/results/agreement/binary.parquet`, [[Konfiguracja]]: `configs/agreement/binary/all.toml`),
zawężona do 13 wybranych wariantów (`data.METHODS`), oraz ich czasów predykcji
(`data/results/time/binary_real.parquet`, `configs/time/binary/real.toml`).
Powstała jako niezależna od dawnego pakietu `analysis/` (usuniętego 2026-12-17). Kod jest napisany od nowa, z czytelnością przed
szybkością. Z reszty repozytorium bierze tylko czytniki [[storage]] (`iter_runs`,
`read_identity`), katalogi
[[paths]] i opis zbiorów syntetycznych z `data/generated/manifest.csv` ([[generate]]).
Wynikiem analizy są wyłącznie pliki CSV. Wykresy do pracy zapisuje osobny skrypt `tradeoff.py`.

```powershell
python -m analysis2.binary_analysis
python -m analysis2.binary_analysis --rebuild --target 0.98 --alpha 0.05
python -m analysis2.binary_analysis --time-results data/results/time/binary_real.parquet
python -m analysis2.binary_analysis.view
python -m analysis2.binary_analysis.tradeoff   # wykresy do data/plots/
```

Wyniki trafiają do `data/results/analysis2/binary/`. Liczniki z pliku wyników (jedno
przejście, ok. 45 s) są w `cache/counts.parquet`. Kolejne uruchomienia biorą je stamtąd,
chyba że plik wyników jest nowszy albo podano `--rebuild`. `view.py` to notatnik (`# %%`),
który czyta pliki CSV i pokazuje tabele oraz wykresy (diagramy rang z CD, WR a ΔAcc
metod z WR ≥ 95% (`WR_MIN`), mapę ciepła zbiorów syntetycznych, przyspieszenie względem
pełnego lasu z IQR). Na początku ma tabelę wariantów i słownik skrótów, a przed każdą
sekcją opis „Co badamy”. Kolor na wykresach = rodzina, znacznik = wariant w rodzinie.

## Analizowane warianty

`data.METHODS`: `pi = 0.98`, kolejność drzew `fixed` (bez `shuffled` i `random`),
kalibracja out-of-bag (bez `*_val`).

| Rodzina | Warianty |
|---|---|
| IB | `IB_pi98` |
| HYPER | `HYPER_pi98`, `HYPER_pi98_bal` (`prior_balance`) |
| OWN | `OWN_lam0.25_pi98`, `OWN_lam0.5_pi98`, `OWN_lam0.75_pi98` (bez reguły GLEE) |
| GLEE | `GLEE_pi98` (`min_votes = 15`, domyślne przy `pi = 0.98`) |
| MARGIN | `MARGIN_k-1`, `MARGIN_k0`, `MARGIN_k1`, `MARGIN_k2` |
| MARGIN_WC | `MARGINWC_k2_norm` |
| SOFTMAX | `SOFTMAX_pi98` (temperatura kalibrowana out-of-bag) |

Odniesienia: `full_voting` (głosowanie twarde) w każdej tabeli, `rf_sklearn` tylko w T6.
`data.PROPOSED = "OWN_lam0.5_pi98"` to odniesienie Wilcoxona i W/T/L. Wariant, którego nie
ma w pliku wyników, kończy analizę błędem. Cache liczników obejmuje wszystkie metody pliku,
więc zmiana `METHODS` nie wymaga `--rebuild`.

## Moduły

| Plik | Rola |
|---|---|
| `data.py` | wybrane warianty i ich rodziny, właściwości zbiorów, liczniki jednego lasu, metryki przebiegów |
| `tables.py` | kontrole poprawności i T1 |
| `__main__.py` | kolejność kroków |
| `view.py` | notatnik do przeglądania wyników |
| `tradeoff.py` | wykresy kompromisu WR a zgodność (z `cache/counts.parquet`) |

Testy, pozostałe tabele, cache, czasy i zapis CSV są wspólne z [[multiclass_analysis]]
i [[regression_analysis]]: [[common]].

## Jednostki i oznaczenia

- **Komórka** to (zbiór, wariant lasu: `class_weight`, `model`, `bag_max_features`;
  [[common#Wybór lasów i metod]]): 19 zbiorów (8 syntetycznych i 11 rzeczywistych),
  a `imbalanced` i `rare_event` mają drugi las z `class_weight = "balanced"`, czyli razem
  21 komórek. Plik zgodności ma tylko las losowy (`model = "rf"`); zespoły bagging byłyby
  kolejnymi komórkami, poza testami między zbiorami.
- **Przebieg** to (seed, fold): 25 na komórkę. Brany jest tylko las z całej części uczącej
  (`train_set = "train"`); las `train_no_val` służy wariantom `*_val`, których tu nie ma.
- Jednostką porównania jest metoda (wariant). Rodzina (`method_type`) jest tylko kolumną
  pomocniczą do kolorów.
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
| `T2_main.csv` | każda metoda (z pełnym lasem) na każdej komórce, średnie po przebiegach z przedziałami 95%. Metryki nieograniczone i różnice: t z wariancją Nadeau–Bengio `(1/J + n_test/n_train) s²`. `wr`, `dis`: bootstrap BCa przycięty do [0, 1]; ten pomija nakładanie się zbiorów uczących, więc jest raczej za wąski |
| `T3_friedman.csv`, `T3_ranks.csv` | Friedman i średnie rangi z CD Nemenyiego (dane do diagramów CD) |
| `T3_wilcoxon.csv` | Wilcoxon `PROPOSED` vs metoda po zbiorach, Holm, średnia różnica z przedziałem, korelacja rangowo-dwuseryjna, `min_possible_p` |
| `T3_within_dataset.csv`, `T3_wtl.csv` | `PROPOSED` − metoda na każdej komórce (Nadeau–Bengio, Holm po komórkach) i liczba wygranych / remisów / porażek |
| `S4_sensitivity.csv` | każda metoda uśredniona po zbiorach, odsetek zbiorów z `agree ≥ target` i stratą ≤ `loss` |
| `S4_pi_target.csv` | cel `pi` a obserwowana zgodność na zbiorach (metody z `pi`) |
| `T6_speed.csv` | na (scenariusz, metoda): przyspieszenie = czas `full_voting` / czas metody na tym samym lesie, średnia, mediana, Q1, Q3, IQR po 55 lasach, średni czas na próbkę [µs]. Bez pliku czasów T6 jest pomijane |
| `T6_speed_per_dataset.csv` | średnie przyspieszenie na (scenariusz, zbiór, metoda) po 5 foldach |

Pliki poprzedniej wersji (`C_configs`, `A_tuned_runs`, `T4_fixed_budget`, `T5_defaults`)
są usuwane z katalogu wyjściowego przy każdym uruchomieniu.

## Wykres kompromisu

`tradeoff.py` rysuje średnie WR (oś X) i średnią zgodność z pełnym lasem (oś Y) każdej metody,
uśrednione po zbiorach na lesie domyślnym (te same liczby co w `S4_sensitivity.csv`).
Zapisuje do `data/plots/` ([[paths]]) dwa wykresy, każdy jako PDF i PNG:

- `binary_tradeoff_pi`: metody dobierające liczbę drzew do próbki (IB, HYPER, OWN, GLEE,
  SOFTMAX; słownik `ADAPTIVE`). OWN ma podpis **MIX**, bo tak metoda nazywa się w pracy;
  w kodzie i plikach wyników zostaje `OWN`;
- `binary_tradeoff_margin`: rodzina MARGIN, czyli stała liczba drzew dla wszystkich próbek
  (słownik `MARGIN`); pusty znacznik = wariant `_norank`.

Są osobno, bo zakresy WR (94–98% i 1–96%) nie mieszczą się czytelnie na jednej osi. Linia
przerywana to obiecana zgodność metod z `pi`, a ciągła łączy warianty różniące się jednym
parametrem (`lambda`, `k`). Napisy są po polsku, bo wykresy trafiają do pracy.

Dane pochodzą z `cache/counts.parquet`, który ma wszystkie metody pliku wyników. Dzięki temu
na wykresie są warianty spoza `data.METHODS` (`MARGINPI_pi98`, `MARGINWC_pi98`, `*_norank` oraz
`OWN_lam0.9_pi98` i `MARGINWC_k1/k0/k-1_norm` z `configs/agreement/binary/extra.toml`):
nie wchodzą one do tabel ani testów. Nowy wariant = wpis w `ADAPTIVE` albo `MARGIN`.

## Szczegóły implementacji

- Klasa pozytywna (macierz pomyłek, MCC) to klasa mniejszościowa w całym pliku zbioru,
  więc jest ta sama we wszystkich foldach.
- Kontrola „próbki po wszystkich `T` drzewach zgadzają się z pełnym lasem” pomija
  `rf_sklearn` i metody z `voting = "soft"` w `params` (GLEE, SOFTMAX): miękki głos
  wszystkich drzew może się różnić od twardego.
- Kontrola krzyżowa (2026-12-05, wersja z rodzinami): zgodność i odsetek drzew na
  wariant i komórkę są równe wartościom z ówczesnego `analysis/guarantee.py` (różnica ≤ 1e-6). Accuracy,
  balanced accuracy i MCC jednego przebiegu zgadzają się z `sklearn.metrics`.
- Czas na próbkę w T6: `time_s / n_test` w scenariuszu batch, `time_s / n_online`
  w online (`n_online` jest już ograniczone do `n_test`).

Uzasadnienie wyborów (wybór wariantów, czas z pliku celu CZAS, zakres analizy):
[[Decyzje projektowe#Analiza analysis2]].
