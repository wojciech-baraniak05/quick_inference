---
tags: [index, wymagania]
źródło: dokument wymagań (Lab 1, wersja 1.0)
aliases: [Spełnienie wymagań, Status wymagań]
---

# Spełnienie wymagań — stan na 24.11.2026

Zestawienie wymagań z dokumentu wymagań (Lab 1, wersja 1.0) z kodem w repozytorium
(gałąź `feat/parquet-results`; liczby testów, pokrycie i odwołania do kodu zaktualizowane
29.11.2026). Dla każdego wymagania: status, miejsce w kodzie i czego
brakuje.

Legenda: ✅ spełnione · 🟡 częściowo · ❌ niespełnione · ⏳ poza bieżącym etapem
(zaplanowane na późniejszy kamień milowy) · ➖ poza MVP

Sprawdzone przy tej analizie:
- `python -m pytest` (29.11.2026): **164 przypadki testowe, wszystkie przechodzą**
  (ok. 19 s), pokrycie 71% całego kodu / 92% biblioteki (`python -m pytest --cov`),
- zbiory w `data/generated/` i `data/real_data/`: **żaden nie zawiera braków danych**,
- `data/results/classification_all.parquet` (21 zbiorów × 10 seedów): stosunek czasu
  `full_voting` do `rf_sklearn` (NF-03).

## Podsumowanie

| ID    | Wymaganie                                 | Status                                                                          |
| ----- | ----------------------------------------- | ------------------------------------------------------------------------------- |
| WF-01 | Uruchomienie porównania jednym poleceniem | 🟡                                                                              |
| WF-02 | Binarna, wieloklasowa, regresja           | ✅                                                                               |
| WF-03 | Cztery metody z literatury                | ✅                                                                               |
| WF-04 | Metoda własna                             | ✅                                                                               |
| WF-05 | Metryki jakości                           | ✅ ([[report]]; AP z rozkładu głosów `y_proba`)                                  |
| WF-06 | Metryki kosztu inferencji                 | 🟡 (analiza ✅ [[report]]; rozgrzewka i rozrzut po powtórzeniach w benchmarku ❌) |
| WF-07 | Testy statystyczne                        | ✅ ([[report]], [[stat_tests]])                                                  |
| WF-08 | Wieloetykietowa                           | ➖ (brak, zgodnie z planem)                                                      |
| NF-01 | Powtarzalność wyników                     | 🟡                                                                              |
| NF-02 | Pokrycie testami ≥ 50%                    | ✅ (73% biblioteki `quick_inference`)                                            |
| NF-03 | Narzut ≤ 1,2× względem `predict`          | ✅ (online), 🟡 (batch)                                                          |
| MVP   | Katalog 20 zbiorów                        | 🟡                                                                              |
| MVP   | Publikacja w PyPI                         | ⏳ / ❌                                                                           |

### Aktualizacja: `analysis/report.py` (24.11.2026)
Raport [[report]] ([[evaluation]], [[stat_tests]]) zamyka po stronie analizy braki
opisane niżej w WF-05–WF-07:
- **WF-05**: balanced accuracy, average precision (binarna: klasa mniejszościowa,
  wieloklasowa: makro), MSE / MAE / R² dla regresji — dla wszystkich grup zbiorów. AP
  z rozkładu głosów odpytanych drzew: benchmark zapisuje go (`save_proba`, kolumna
  `y_proba`) z głosów mierzonego wywołania, liczony poza pomiarem czasu, więc `time_s`
  obejmuje tylko predykcje; dla starszych plików AP z twardych predykcji;
- **WF-06**: mediana i rozrzut (IQR, std, min, max po przebiegach i per zbiór po seedach)
  czasu, ms na próbkę w trybie online, średnia liczba drzew, przyspieszenie vs pełny
  zespół i vs `rf.predict`, odsetek zgodnych predykcji; w regresji zgodność w błędzie
  względnym ≤ ε (`--eps`); NF-03 w `overhead.csv`;
- **WF-07**: kalibracja progów do zgodności `--target` na części walidacyjnej zbioru
  testowego; McNemar metoda vs pełny zespół na każdym zbiorze klasyfikacyjnym; Wilcoxon
  dla wszystkich par metod; Friedman + Nemenyi dla wszystkich metod; osobno klasyfikacja
  i regresja, na przyspieszeniu i zgodności; Holm dla porównań parami; statystyki,
  p-wartości, decyzje; poziom istotności `--alpha`;
- **tabele zbiorcze** (MVP 3.4, WF-01): `summary_*.{csv,md,tex}`, `tests_*.{csv,md,tex}`
  i `report.md` w `data/results/report/`.

Nadal po stronie benchmarku: rozgrzewka
i czasy pojedynczych powtórzeń (WF-06), wywołanie raportu w tym samym poleceniu co
benchmark (WF-01), siatka `pi` w configach (kalibracja potrzebuje kilku progów na rodzinę).

---

## Wymagania funkcjonalne

### WF-01 — Uruchomienie porównania metod 🟡
**Spełnione:**
- jedno polecenie z plikiem konfiguracyjnym:
  `python -m benchmark configs/agreement/binary/all.toml` — [[run]] (`benchmark/run.py`), [[config]]
  (`benchmark/config.py`);
- konfiguracja obejmuje zbiory (`benchmark.datasets`), hiperparametry lasu (`[forest]`,
  `[forest.per_dataset.*]`), metody i ich parametry (`[[methods]]`), ziarna (`benchmark.seeds`)
  i podział (`benchmark.folds`: walidacja krzyżowa albo train/test) — `config.toml`
  i gotowe pliki w `configs/` (cel zgodności `agreement/<zadanie>/all.toml`, cel czasu
  `time/` — na razie pusty, szybkie sprawdzenia `check/<zadanie>.toml`, dla grup binarnej,
  wieloklasowej i regresji);
- dla każdego zbioru, seeda i foldu trenowany jest las i uruchamiane wszystkie metody —
  pętla główna `benchmark/run.py` ([[run]]), [[measure]];
- surowe wyniki trafiają do jednego pliku Parquet (`benchmark.out_file`) i są dopisywane
  po każdym przebiegu — [[storage]] (`BenchmarkSuite`, `store_runs`, `benchmark/storage.py`).

**Brakuje:**
- tabele zbiorcze **nie** powstają w tym samym poleceniu co benchmark: trzeba osobno
  uruchomić `python -m analysis.report` ([[report]], zapisuje tabele w
  `data/results/report/`), `python -m analysis.summary <plik>` ([[summary]], tylko
  konsola) albo `analysis/binary.py` ([[binary]]);
- metryki nie są wybierane w konfiguracji (scenariusz akceptacyjny wymienia „metryki”
  w pliku konfiguracyjnym) — liczone są zawsze wszystkie.

### WF-02 — Klasyfikacja binarna, wieloklasowa i regresja ✅
- `benchmark.task = "classification" | "regression"` wybiera `RandomForestClassifier`
  albo `RandomForestRegressor` — `train_forest` w `benchmark/data.py`;
- wieloklasowa: pełne tablice (`multiclass = "full"`, do 3 klas przy 501 drzewach) oraz reguła
  dla lidera i `k − 1` najsilniejszych rywali (`multiclass = k`, `"pair"` = 2, dowolna liczba
  klas) dla IB, HYPER i `own`;
  GLEE i MARGIN działają dla dowolnej liczby klas — [[ib_pruning]], [[hyper]], [[glee]],
  [[margin]], [[base]] (`stop_top`);
- regresja: kryterium stabilizacji średniej w tolerancji `delta` / `delta_std` z ufnością `pi`
  (`glee_reg`, `own_reg`; `ib_reg` w [[archive]]) — [[regression]], [[calibration]], [[own_regression]];
- format predykcji zgodny z pełnym zespołem (etykiety klas / wartości `float`), sprawdzane
  testami batch = online i „próbki z wszystkimi drzewami = full_voting” — [[Testy]].

### WF-03 — Metody wczesnego zatrzymania z literatury ✅
| Metoda | Publikacja | Klasa | Rozszerzenie |
|---|---|---|---|
| IB pruning | Hernández-Lobato i in., TPAMI 2009 | `IBPruning` (`src/quick_inference/ib_pruning.py:98`) | regresja: `ib_reg` (`IBRegression`, wycofana, `archive.py`), wiele klas: `multiclass = k` |
| HYPER | Soto i in., NIPS 2016 | `Hyper` (`src/quick_inference/hyper.py:207`) | wiele klas: `multiclass = k` (`rivals`), kalibracja `calib = "val"` |
| GLEE | Basilico i in., ICDM 2011 (COMET) | `Glee` (`src/quick_inference/glee.py:49`) | regresja: `glee_reg` (`GleeRegression`, `glee_regression.py`) |
| MARGIN | Barbareschi, Emmanuele, DSN-W 2025 | `MarginEarlyStop` (`src/quick_inference/margin.py:102`) | kalibracja `calib = "val"`; warianty własne `MarginPi` (`margin_pi`) i `MarginWorstCase` (`margin_wc`) |

- sekwencyjna ewaluacja drzew i zatrzymanie: `SequentialPruning` (`src/quick_inference/base.py`),
  `FixedVoting` (`base.py`, MARGIN i jego warianty — stała liczba drzew);
- każda metoda zwraca `(y_pred, n_used)` — interfejs `InferenceMethod` (`base.py`);
- rejestr metod do konfiguracji — `METHOD_TYPES`, [[registry]];
- rozszerzenia są udokumentowane w notatkach metod ([[Przegląd metod]]) i w `docs/kod/`.

Uwaga: HYPER i MARGIN nie mają wariantu regresyjnego (WF-02 × WF-03 dla regresji pokrywają
IB, GLEE i metoda własna). Warto to jawnie zapisać w dokumencie modelowania jako decyzję
(margines i a priori złożeń głosów nie mają prostego odpowiednika w regresji).

### WF-04 — Własna metoda wczesnego zatrzymania ✅
- klasyfikacja: `Own` (`src/quick_inference/own.py`) — HYPER z a priori
  `lam · P_OOB + (1 − lam) · P_jednostajny`, wariant z regułą GLEE (`glee = true`)
  i dla `k` klas (`multiclass = k`);
- klasyfikacja: `SoftmaxStop` (`src/quick_inference/softmax.py`, `type = "softmax"`) —
  stop, gdy softmax(`beta` · głosy) daje liderowi `≥ pi`, z `beta` kalibrowaną pod zgodność
  `pi` ([[Metoda SOFTMAX]]);
- regresja: `OwnRegression` (`own_regression.py`) — GLEE z rozrzutem startującym od mediany wariancji OOB (`t_oob`, `sigmaoob_2`);
- próg ufności `pi`; kilka coraz bardziej restrykcyjnych progów = kilka bloków `[[methods]]`
  z różnym `pi`, a krzywą koszt–zgodność czyta [[tradeoff]] (`at_agreement`,
  `analysis/tradeoff.py`);
- zwraca predykcję i liczbę drzew dla każdej próbki (kolumny `y_pred`, `n_used` w pliku wyników);
- testy: `lam = 0` ≡ IB (`test_own_lam0_equals_ib`), przedrostek głosów i gwarancja
  zgodności (`test_prefix_and_guarantee`) w `tests/test_hyper_own.py`; `own_reg`: wartość startowa z wariancji out-of-bag i reguła ze wzoru
  (`test_own_reg_prior_and_rule` w `tests/test_regression.py`), [[Testy]].

Scenariusz „kilka progów”: `configs/agreement/<zadanie>/all.toml` liczą każdą rodzinę (także
metodę własną) dla `pi` 0,95 i 0,98 (MARGIN: `k` −1 / 0 / 1 / 2).

### WF-05 — Metryki jakości predykcji ✅
| Metryka | Gdzie | Status |
|---|---|---|
| accuracy, precision, recall, F1 (makro) | `method_metrics` (`analysis/metrics.py`), `classification_quality` ([[evaluation]]) | ✅ |
| balanced accuracy | `classification_quality` ([[evaluation]], wszystkie grupy), `quality` w `analysis/binary.py` | ✅ ([[metrics]] go nie liczy) |
| average precision | `proba_average_precision` ([[evaluation]]) z rozkładu głosów `y_proba` | ✅ |
| MAE, R² | `metrics.py` | ✅ |
| MSE | `regression_quality` ([[evaluation]]); [[metrics]] liczy RMSE | ✅ |

Average precision liczona jest z rozkładu głosów odpytanych drzew (patrz „Wizja systemu”):
metody klasyfikacyjne mają `predict_proba_batch` / `predict_proba_one`, a benchmark zapisuje
rozkład w kolumnie `y_proba` (`save_proba = true`) z głosów mierzonego `predict_votes_*`,
poza pomiarem czasu ([[measure#ForestMethods.run]]); dla starszych plików AP z twardych predykcji.

Dodatkowo (ponad wymaganie) `analysis/binary.py` liczy MCC, F1 klasy rzadkiej i zgodność
zbalansowaną.

### WF-06 — Metryki kosztu inferencji 🟡
**Spełnione:**
- tryb predykcji pojedynczej próbki: scenariusz `online` — [[modes#Scenariusze]],
  `ForestMethods._predict` (`benchmark/measure.py`);
- wielokrotne powtórzenia i mediana czasu: `n_repeats`, `ForestMethods.run`;
- średnia / mediana / maksymalna liczba drzew i `trees_frac` — `metrics.py`;
- przyspieszenie względem pełnego zespołu we własnej implementacji (`speedup_vs_full`)
  i względem `rf.predict` (`speedup_vs_rf`, gdy `sklearn_soft_voting = true`) — `metrics.py`;
- odsetek predykcji zgodnych z pełnym zespołem (`agree_full`, w regresji w tolerancji `delta`);
- predykcja w jednym wątku (`rf.set_params(n_jobs=None)` po treningu, `train_forest` (`data.py`)).

**Brakuje:**
- **rozgrzewki** (warm-up) przed pomiarem — w `ForestMethods.run` pierwszy powtórzony pomiar
  wchodzi do mediany;
- **rozrzutu czasu** z powtórzeń: zapisywana jest tylko mediana (`time_s`), pojedyncze czasy
  są odrzucane; `analysis/binary.py` podaje odchylenie po seedach, a nie po powtórzeniach;
- czas w trybie `online` obejmuje pętlę Pythona po `n_online` próbkach jako całość
  (czas na próbkę = `time_s / n`), bez rozkładu czasu pojedynczych predykcji.

### WF-07 — Testy statystyczne ✅
Pełny zestaw jest w [[report]] ([[stat_tests]], [[evaluation#calibrate]]): McNemar metoda
vs pełny zespół na każdym zbiorze klasyfikacyjnym, Wilcoxon dla wszystkich par metod,
Friedman + Nemenyi, Holm, kalibracja progów do `--target`, poziom istotności `--alpha`;
osobno klasyfikacja i regresja, na przyspieszeniu i zgodności; statystyki, p-wartości
i decyzje w tabelach. Wcześniejsza analiza w `analysis/binary.py` (rozdział 9, [[binary]])
dotyczy **tylko klasyfikacji binarnej**:

| Test                            | Wymaganie                                                                       | Stan w kodzie                                                                                                                       |
| ------------------------------- | ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| McNemar                         | metoda vs pełny zespół, każdy zbiór                                             | ✅ dokładny, per przejście (zbiór × seed, foldy zsumowane), Holm per metoda i seed (9.2, `stat_tests.mcnemar_table`)                 |
| Friedman + Nemenyi              | wszystkie metody, osobno klasyfikacja i regresja, na przyspieszeniu i zgodności | 🟡 jest (9.4: F Imana–Davenporta, post-hoc z kontrolą, diagram CD), ale na `bal_accuracy`, `trees_frac`, `ms_per_sample` — **brak zgodności**; brak regresji i wieloklasowej |
| Wilcoxon                        | pary metod, przyspieszenie i zgodność                                           | 🟡 tylko metoda vs `full_voting` (test główny, Holm po k − 1), na balanced accuracy i czasie — **brak zgodności** (9.5)             |
| Korekta Holma                   | porównania parami                                                               | ✅ `holm` w `stat_tests.py`                                                                                                          |
| statystyki, p-wartości, decyzja | —                                                                               | 🟡 p-wartości i decyzje są; statystyki testowe wypisywane tylko dla Friedmana                                                       |

**W `binary.py` brakuje (uzupełnia to [[report]]):**
- analizy statystycznej dla klasyfikacji wieloklasowej i regresji (odpowiedniki
  `analysis/binary.py`);
- **kalibracji progów** metod progowych na zbiorze walidacyjnym do zadanej zgodności przed
  testami — [[tradeoff]] odczytuje koszt przy zadanej zgodności z krzywej na **zbiorze
  testowym**, a `calib = "val"` dotyczy a priori HYPER / `own` / MARGIN, a nie doboru `pi`;
- zadawanego poziomu istotności z konfiguracji (`ALPHA` jest stałą w skrypcie).

Ponad wymaganie: test dwumianowy `agree_full ≥ pi` (9.1 w `binary.py`) i TOST równoważności
accuracy / balanced accuracy.

### WF-08 — Klasyfikacja wieloetykietowa ➖
Poza MVP; nie zaimplementowano (`FastTree` odrzuca drzewa wielowyjściowe, `trees.py`).
Reguła `multiclass = k` dotyczy wielu klas, nie wielu etykiet.

---

## Wymagania niefunkcjonalne

### NF-01 — Powtarzalność wyników 🟡
- ziarna: podział danych, las (`random_state=seed`, `train_forest` (`data.py`)), permutacje drzew
  (`seed` metody, generator tworzony od nowa w `fit`), generowanie zbiorów (`seed` w `config.toml`);
- test powtarzalności losowej kolejności (`test_random_order` w `tests/test_glee.py`) został
  usunięty 2.12.2026 przy odchudzeniu testów ([[Testy#Decyzje]]); powtarzalności
  `order="random"` nic obecnie nie sprawdza.

Brakuje testu całego przebiegu (dwa uruchomienia benchmarku z tymi samymi ziarnami → te same
predykcje). Uwaga: trening z `n_jobs=-1` jest deterministyczny w scikit-learn przy ustalonym
`random_state`, ale nie zostało to sprawdzone w repozytorium.

### NF-02 — Pokrycie kodu ≥ 50% ✅
- Od 2.12.2026 testy (`tests/`, opis w [[Testy]]) obejmują tylko bibliotekę
  `quick_inference`: 18 funkcji, 43 przypadki, ok. 4 s (zestaw celowo odchudzony z 535
  przypadków i 96% pokrycia do najważniejszych testów). Każda wartość oczekiwana pochodzi
  ze źródła niezależnego od kodu (scikit-learn, wzory z artykułów, dokumentacja, gwarancje
  metod); z 23 wstrzykniętych błędów obecny zestaw wykrywa 14 (sprawdzenie mutacyjne). `benchmark/`, `analysis/` i `data_generate/` nie są testowane
  ([[Testy#Decyzje]]);
- pomiar: `python -m pytest --cov` (`.coveragerc` mierzy tylko `src/quick_inference`,
  `pytest-cov` w `requirements-dev.txt`), stan na 2.12.2026:

| Zakres | Instrukcje | Pokrycie |
|---|---|---|
| biblioteka `src/quick_inference` | 1586 | **73%** |
| najsłabiej pokryte moduły: `validation`, `own_regression`, `glee`, `ib_pruning`, `hyper` | — | 26–62% |

Poprzedni zestaw (do 1.12.2026: 164 przypadki, także konfiguracja, zapis wyników, metryki
i raport) dawał 71% całego kodu i 92% ówczesnej biblioteki (`src/methods`,
`src/benchmarking`, `analysis/`, `src/config.py`).

Przy pomiarze 24.11.2026 wyszedł błąd składni w niezacommitowanej zmianie `analysis/summary.py`
(dosłowny znak nowej linii w f-stringu w `print_at_agreement`). Został poprawiony na `\n`.
Brak testu `summary.py` sprawił, że `pytest` go nie wykrył.

### NF-03 — Niski narzut implementacji ✅ (online) / 🟡 (batch)
Stosunek czasu `full_voting` (wszystkie drzewa, własna implementacja) do `rf_sklearn`
(`rf.predict`, `n_jobs=1`) w `data/results/classification_all.parquet` (210 przebiegów):

| Scenariusz | mediana | min | max | przebiegi > 1,2× |
|---|---|---|---|---|
| online (pojedyncza próbka — tego dotyczy NF-03) | **0,07×** | 0,05× | 0,13× | 0 |
| batch | 0,92× | 0,32× | 1,39× | 2 (`binary_large` seed 10: 1,26×, `binary_multi_features` seed 3: 1,39×) |

Wymaganie dla pojedynczej próbki jest spełnione z dużym zapasem dzięki `FastTree`
(`base.py`), który omija walidację wejścia `tree.predict`. Kompilacja (Numba / Cython)
z założeń nie była potrzebna. Uwaga: `rf_sklearn` to soft voting, `full_voting` hard voting
— porównanie dotyczy kosztu, a predykcje mogą się różnić (`agree_rf`).

Tabela dotyczy plików wyników sprzed 2026-12-02, w których `rf_sklearn` wołał
`rf.predict` (walidacja + joblib, ok. 12,8 ms na próbkę przy 501 drzewach). Od 2026-12-02
`rf_sklearn` liczy ten sam soft voting na `FastTree` (ok. 1,4 ms na próbkę,
[[reference#SklearnRF]]), więc w nowych wynikach stosunek `full_voting` / `rf_sklearn` porównuje
hard i soft voting w tej samej implementacji (online ok. 0,7×), a nie narzut wywołania
scikit-learn. Narzut samego `rf.predict` względem `FastTree` pokazują liczby powyżej.

---

## Zakres MVP i założenia

### Katalog 20 zbiorów danych 🟡
- zbiory syntetyczne: 10 binarnych, 11 wieloklasowych, 8 regresyjnych (w tym `*_check`)
  — [[generate]]; rzeczywiste: SUSY, Shuttle, Gas Turbine — [[download]];
  razem 32 pliki, więc liczba ≥ 20 jest spełniona;
- pokrywane cechy: zbalansowane / niezbalansowane (`imbalanced`, `rare_event`,
  `multi_rare_class`) ✅, cechy zależne (`collinear_unscaled`, `reg_collinear`) ✅,
  dane rzeczywiste ✅ (po jednym na typ zadania);
- **braki danych ❌**: żaden zbiór nie zawiera wartości `NaN`. Mechanizm jest gotowy
  (`FastTree` używa `tree_.apply`, który stosuje kierunek braków z treningu scikit-learn),
  ale nie ma zbioru ani testu, który by to sprawdzał (założenie o odtworzeniu reguły
  scikit-learn dla braków danych);
- dawne README podawało 11 binarnych / 12 wieloklasowych / 9 regresyjnych zbiorów, a w
  `data/generated/` jest ich 10 / 11 / 8; [[Formaty danych#Dostępne zbiory]] nie podaje już liczb;
- formalny katalog (specyfikacja z M2: który zbiór pokrywa którą kombinację cech) nie jest
  zapisany w repozytorium poza tabelą w [[Formaty danych#Dostępne zbiory]].

### Publikacja biblioteki w PyPI ⏳ / ❌
Brak `pyproject.toml` (ani `setup.py`), więc kod nie jest pakietem instalowalnym; zależności
są przypięte tylko w `requirements.txt` (brak zakresów wersji dla biblioteki). Termin: M5
(17.12.2026).

### Założenia
| Założenie | Status |
|---|---|
| Python ≥ 3.12 | ✅ `README.md`, `requirements.txt` (testowane na 3.15) |
| przypięte wersje (`pandas==3.0.6`, `scikit-learn==1.9.1`, NumPy, SciPy) | ✅ `requirements.txt` (brak osobnego pliku blokady i zakresów dla PyPI) |
| obsługa braków danych jak w scikit-learn | 🟡 mechanizm przez `tree_.apply`, brak zbioru i testu |
| pomiar na jednym wątku, w obrębie jednej maszyny | ✅ `train_forest` (`data.py`) (`n_jobs=None` po treningu) |
| tylko CPU, < 8 GB RAM | ✅ CPU; zużycie pamięci niemierzone (SUSY: 5 mln wierszy) |

### Harmonogram — artefakty M2 / M3 (stan na 24.11.2026)
- M3 (moduły główne): rdzeń ewaluacji, 4 metody, metoda własna, wczytywanie zbiorów,
  konfiguracja i runner — **zrobione**;
- M2: repozytorium ✅, **CI ❌** (brak `.github/` ani innej konfiguracji CI);
- M4 (03.12.2026) częściowo wyprzedzone: testy jednostkowe, metryki, testy statystyczne
  (wszystkie zadania, [[report]]), pomiar pokrycia, kalibracja progów (`--target`).

## Do zrobienia (priorytet wg najbliższych terminów)
1. ~~Pomiar pokrycia~~ (24.11.2026: 63% / 87%, 29.11.2026: 71% / 92%); dodać test
   `analysis/summary.py` i `benchmarking/data.py` — NF-02, M4.
2. ~~Kalibracja `pi` do zadanej zgodności~~ ([[report]] `--target`, na części zbioru
   testowego) — WF-07, M4.
3. ~~Testy statystyczne dla wieloklasowej i regresji; Wilcoxon dla par metod; Friedman /
   Wilcoxon na zgodności i przyspieszeniu~~ ([[report]]) — WF-07, M4.
4. ~~Balanced accuracy, MSE, zapis rozkładu głosów i average precision~~ ([[evaluation]],
   `save_proba`) — WF-05.
5. Rozgrzewka i zapis rozrzutu czasu z powtórzeń — WF-06.
6. Zbiory z brakami danych + test zgodności z `rf.predict` na `NaN` — MVP, założenia.
7. CI (np. GitHub Actions z `pytest`) — M2.
8. `pyproject.toml` i publikacja w PyPI — M5.
9. Zapis tabel zbiorczych w tym samym poleceniu co benchmark (osobno robi to [[report]])
   — WF-01.
