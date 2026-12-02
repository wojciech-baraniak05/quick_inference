---
tags: [index, testy]
źródło: tests/
---

# Testy — `tests/`

Uruchomienie z katalogu głównego (konfiguracja w `pyproject.toml`,
`[tool.pytest.ini_options]`; katalog główny (`benchmark`, `data_generate`, `analysis`)
i `src/` są na ścieżce, więc testy działają też bez `pip install -e .`):

```powershell
python -m pytest
```

Pokrycie kodu (NF-02, konfiguracja w `.coveragerc`, `pytest-cov` z `requirements-dev.txt`):

```powershell
python -m pytest --cov
```

Stan na 29.11.2026 (164 przypadki testowe ze 110 funkcji, ok. 19 s): **71%** całego kodu,
**92%** biblioteki (`src/methods`, `src/benchmarking`, `analysis/` bez skryptów `binary.py`
i `summary.py`, `src/config.py`; nazwy sprzed przeniesienia do pakietu
`quick_inference`), **94%** samych metod. Od 1.12.2026 `analysis/`
(skrypty badawcze) nie jest testowane ani mierzone, poza `metrics` i `tradeoff`
w `test_pipeline.py`; `tests/test_analysis_report.py` usunięto. Bez testów: pętla
benchmarku [[run]] (jej części sprawdza porównanie wyników przed i po zmianie,
[[Decyzje projektowe#Pakiet quick_inference]]). `data_generate` testuje
`tests/test_data_generate.py` (bez sieci).
Szczegóły: [[Wymagania#NF-02 — Pokrycie kodu ≥ 50% ✅]].

## conftest.py — wspólne dane i pomocnicze
Lasy są małe (`T = 51` — nieparzyste, a tablica `T51_L2_pi95.npz` jest w repo), żeby cały
zestaw liczył się w kilkanaście sekund. Etykiety klas celowo **nie są** `0..l-1` (napisy,
liczby z przerwami) — wyłapuje to pomyłki indeks / etykieta.

| Nazwa                       | Co robi                                                                          |
| --------------------------- | -------------------------------------------------------------------------------- |
| `Case`                      | dataclass: `rf, X_train, y_train, X_val, y_val, X_test, y_test`                  |
| `_split`                    | test 30%, potem walidacja 20% części uczącej                                     |
| `_classification`           | `make_classification` (8 cech), etykiety z `labels`, las 51 drzew, `max_depth=4` |
| `binary`                    | fixture: 2 klasy `"neg"`, `"pos"`                                                |
| `three`                     | fixture: 3 klasy `3, 7, 10`                                                      |
| `five`                      | fixture: 5 klas — za dużo stanów dla pełnych tablic IB / HYPER                   |
| `regression`                | fixture: las regresyjny (`make_regression`, `max_depth=5`)                       |
| `all_vote_states`           | wszystkie stany głosów `(l,)` o sumie w `[s_min, s_max]`                         |
| `tree_index_predictions`    | predykcje każdego drzewa jako indeksy klas (przez sklearn)                       |
| `full_vote`                 | hard voting liczony wprost (opcjonalnie podzbiór drzew)                          |
| `check_batch_equals_online` | sprawdza, że `predict_batch` = `predict_one` próbka po próbce                    |

## test_methods.py — metody klasyfikacyjne
- **[[base]]**: `FastTree` = sklearn; `_X32` odrzuca zły kształt; `full_voting` = głosowanie
  wprost; `shuffled` nie modyfikuje wspólnej listy drzew.
- **[[voting]]**: `rf_sklearn` (soft voting na `FastTree`) = `rf.predict` i
  `rf.predict_proba` (2 i 3 klasy), batch = online.
- **[[oob]]**: `oob_votes` = obliczenie wprost.
- **[[ib_pruning]]**: `p_same` = rozkład beta-dwumianowy; tablica z repo = wygenerowana
  ponownie; próg jest minimalny; tablica innego lasu odrzucana; batch = online; próbki,
  które użyły wszystkich drzew, = `full_voting`; zatrzymana próbka ma rozstrzygnięty
  wynik; `pair` = `full` dla 2 klas.
- **[[hyper]]**: wygładzanie nie daje ujemnych wartości, `mass` zachowuje masę; jednostajne
  a priori → tablica IB; `hyper_table` = brute force dla 3 klas (`hyper_brute_force_stop`);
  `topk_table` wymaga ścisłej przewagi (k = 2, 3); walidacja danych kalibracyjnych; za dużo
  stanów → błąd, `pair` działa; 3 klasy: tablica poprawna i stopuje wcześnie; `pair` = `full`
  dla 2 klas.
- **`multiclass = k`**: walidacja wartości i nazwy `_top{k}` / `_id`; `stop_top` = reguła IB
  na `k` największych głosach (k = 2: dawna reguła pary, k = l: `stop_ib`); IB `k = l` =
  `full`, IB `k = 3` na 5 klasach batch = online; `topk_prior` policzony ręcznie i symetryczny
  względem rywali; `topk_table` = brute force dla 3 klas; `identified` przy `k = l` = `full`,
  nieobecny podzbiór = IB; klucze podzbiorów rosnące; HYPER `k = 3` na 5 klasach (oba
  `rivals`): batch = online, `Own(lam=1)` = HYPER, `Own(lam=0)` = IB `k = 3`; za duże `k` →
  błąd.
- **[[glee]]**: `alpha_from_pi` i `default_min_votes`; `glee_table` = wzór (`glee_stop`);
  brak stopu przed `min_votes`; minimum liczy wszystkie odpytane drzewa (3 klasy);
  `interval = "exact"` = test dwumianowy, minimum 6 drzew przy `pi = 0.98`, nazwa `_cp`;
  kolejność losowa powtarzalna i zgodna z pełnym lasem.
- **[[margin]]**: `margin_drop` = brute force; `n_trees_from_margin`; etykiety → indeksy
  w kalibracji; predykcja pierwszymi `N*` drzewami rankingu; `N*` monotoniczne w `k`,
  duże `k` = `full_voting`. MarginPi: `agreement_curve` = brute force (z brakami głosów
  OOB); `n_trees_for_agreement` pomija szczyt przed spadkiem poniżej `pi`; przy
  `calib = "val"` krzywa = zgodność liczona wprost i `N*` spełnia `pi` od `N*` do `T`;
  `N*` monotoniczne w `pi`; nazwa z configu (`MARGINPI_pi90_norank`). MarginWorstCase:
  `trees_needed` na ręcznych przypadkach i jako rozmiar podzbioru w najgorszym przypadku
  (brute force); `n_trees_for_quantile` = kwantyl „w górę” (bez błędu `0.98 · 100`);
  przy `calib = "val"` `N*` ≥ `N*` MarginPi i zgodność ≥ `pi` dla prefiksów od `N*`;
  `rule = "normal"` = `⌈T(1 − μ + kσ)⌉`, monotoniczne w `k`, bez `pi`; kontrola `pi`/`k`
  względem reguły.
- **[[own]]**: `lam = 1` → HYPER, `lam = 0` → IB pruning; wariant GLEE stopuje przy
  pierwszej z dwóch reguł.
- **[[hyper]] `prior_balance`**: wagi klas prowadzących równe; na głosach 98/2 jeden głos
  na klasę częstą już nie wystarcza (próg > 1); nazwa `_bal`, batch = online.
- **[[base#forest_memo]]**: raz na las i klucz, wynik tylko do odczytu (także zagnieżdżony),
  osobne wpisy dla innego klucza i lasu, nowy wpis po ponownym uczeniu; `array_key` zależy
  od zawartości, kształtu i typu; ta sama lista `oob_predictions` dla tych samych wierszy;
  `val_votes` = głosowanie wprost i `val_predictions` z tej samej macierzy; OWN z GLEE i bez
  dzielą tablicę progów (= `hyper_table` wprost), MARGIN i MARGINPI ranking drzew (`_val`
  osobny); zapis do wspólnej tablicy → `ValueError`.

## test_regression.py — regresja
- `direct_stop` — reguła stopu liczona wprost ze wzoru.
- `rf_sklearn` (`SklearnRFReg`, średnia na `FastRegTree`) = `rf.predict`, batch = online.
- `student_multiplier`, konwencje `sum_sq_threshold`, reguła w pętli = wzór, identyczne
  drzewa nie stopują przed `t_min`, `delta_std` przeliczane w `fit`,
  `oob_variance_stats` = obliczenie wprost. Zobacz [[regression]], [[own_regression#OwnRegression]].
- Kalibracja: `stop_error_rate` = pętla wprost; `path_stats` = wzór; bez kalibracji błąd
  w chwili stopu > `1 - pi`, z `pi_adj` ≤ `1 - pi` (na innych ścieżkach);
  `worst_case_on_paths` na ścieżkach normalnych = `worst_case_level`; tryby `calibrate`
  (nazwy `""`, `_ncal`, `_nocal`, `True`/`False`, brak `X_train` dla `"oob"`);
  `oob_outputs` i stopnie swobody `oob_variance_stats` = obliczenie wprost; `oob_paths`
  pomija próbki z za małą liczbą drzew OOB i stałymi wyjściami; rozrzut `D_t` ścieżek
  `oob_paths` = ścieżek normalnych (bootstrap, bez ściągania średniej do początku ścieżki);
  `scale_grid` obejmuje zakres `delta / sigma` z danych.
- `ib_reg` przy głębokich drzewach: `t_min = 2` → `pi_adj = 1` z ostrzeżeniem, domyślne
  `t_min = 10` zostawia wczesny stop.
- `own_reg`: `nu0 = 0` = `ib_reg`; skalibrowany (`oob`, `normal`) i batch = online;
  `fit_variance_prior` odzyskuje `nu0`, `sigma0_2` z symulacji (i rośnie do granicy przy
  równych wariancjach); `nu0 = "auto"` → nazwa `nuEB`, `t_min = 2`.
- Wspólna kalibracja: `IBREG` i `IBREG_rand` (oraz `OWNREG` i `OWNREG_rand`) liczą `pi_adj`
  raz na las, inne `pi` osobno na tych samych ścieżkach `oob_paths`; wynik = obliczenie
  wprost.

## test_pipeline.py — konfiguracja i benchmark
- **[[config]]** (fixture `load_config` wczytuje TOML z tekstu, `import_config` z pliku):
  wartości domyślne i nadpisania `per_dataset`, walidacja `[forest]`, nieznane
  `val_forest`; `folds` (0 albo >= 2, `TEST_SIZE = 1/K` przy walidacji krzyżowej)
  i `val_size < 1 − udział testu`.
- **[[data]]** (podziały): walidacja krzyżowa — każdy indeks w teście dokładnie raz na
  seed, train ∩ test = ∅, proporcje klas w foldzie, `test_idx` nieposortowane,
  determinizm dla seeda; podział train/test stratyfikowany (±1 próbka); `can_stratify`;
  `val_split` w części uczącej (`val_size` całego zbioru, stratyfikowany).
- **[[registry]]** i **[[methods]]** (benchmark): wybór zadania i duplikaty nazw;
  `methods_for_forest` dzieli po `calib` i zostawia odniesienia; wszystkie configi z repo się budują i przechodzą
  walidację [[config#load_config]].
- **[[runner]]**: wyniki `order = "random"` (GLEE, IB, `ib_reg`) nie zależą od
  `n_repeats` ani od wcześniejszego scenariusza ([[base#reset_rng]]); `reset_rng` powtarza
  pierwsze losowania po `fit`, także przy `seed = None`.
- **[[runner]]**: układ `to_frame` i `release`; `test_idx` (`int32`) zgodne z `y_true`
  w batch i online, poza tożsamością przebiegu, błąd przy złej długości.
- **[[storage]]**: `store_runs` zastępuje tylko policzone metody i dopisuje inne
  ustawienia; przy kilku ramkach w jednym wywołaniu wygrywa późniejsza; brakująca kolumna
  w starych wierszach = `None`; `config` i `git_rev` nie należą do tożsamości przebiegu;
  `StoredRuns` rozpoznaje wiersze z tożsamością złożoną przed treningiem
  (`run_settings`); `code_version` i `dataset_path`; foldy są osobnymi przebiegami,
  a stary plik bez `folds` / `fold` daje ostrzeżenie zamiast nadpisania.
- **[[suite]]**: części scalane jednym `store_runs` w `save()` (późniejszy przebieg
  wygrywa, części usunięte); nieudane scalanie zostawia części, a następny
  `BenchmarkSuite` je scala; ponowienie nieudanego zapisu części.
- **[[metrics]]**: `method_metrics` (klasyfikacja, regresja z `delta`), `compute_metrics`
  grupuje przebiegi i zachowuje kolejność; test end-to-end plik → metryki.
- **[[tradeoff]]**: `method_family` usuwa `_pi` / `_k`; `cost_at` na krzywej
  niezdominowanej (interpolacja, `<=`, `unreachable`); `at_agreement` uśrednia seedy
  w rodzinie.

## test_proba.py — rozkład głosów (`save_proba`)
- **[[base]]**: `predict_proba_batch` / `predict_proba_one` wszystkich metod
  klasyfikacyjnych (IB, HYPER, GLEE, MARGIN, MARGINPI, MARGINWC, OWN): argmax = twarda
  predykcja, suma głosów = `n_used`; `predict_proba_one` odtwarza przebieg `predict_one`;
  `rf_sklearn` = `rf.predict_proba` (batch i online).
- **[[runner]]**: rozkład liczony poza pomiarem czasu z głosów mierzonego
  wywołania, bez drugiego przebiegu (`predict_proba_*` nie są wołane); równy co do bitu
  `predict_proba_*` (także `rf_sklearn` i GLEE z soft votingiem); przy `order = "random"`
  dotyczy permutacji z ostatniego mierzonego powtórzenia (batch i online); tylko
  klasyfikacja.
- **[[storage]]**: zapis i odczyt `y_proba` / `proba_classes` (`proba_matrix`).
- **[[evaluation]]**: `average_precision` = `sklearn` (z remisami); `run_metrics` bierze
  AP z rozkładu głosów.

## test_data_generate.py — zbiory danych (bez sieci)
- **[[generate]]**: `dataset_seed` stały dla nazwy i różny dla wszystkich zbiorów
  generatora; zbiory kontrolne (`SANITY`) poza folderami zadań.
- **[[download]]**: rejestr (29 unikalnych nazw: 11 / 8 / 10 na zadanie, DOI UCI);
  `prepare` na małej ramce: usuwanie kolumn i normalizacja etykiet, kodowanie klas
  `0..l−1` w porządku rosnącym, usuwanie klas < 100 wierszy, `bool` → `int`, przycięcie
  warstwowe (proporcje klas), NaN w cechach liczbowych usuwa wiersz, a w kategorycznych
  zostaje, przycięcie losowe i `target_fn` w regresji.
