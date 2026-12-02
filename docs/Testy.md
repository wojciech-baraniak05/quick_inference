---
tags: [index, testy]
źródło: tests/
---

# Testy — `tests/`

Testy sprawdzają **wejście i wyjście biblioteki `quick_inference`** (`src/quick_inference/`).
Każda wartość oczekiwana pochodzi ze źródła niezależnego od testowanego kodu, a każdy test
ma wskazany błąd, który wykrywa. Zestaw zastąpił 2.12.2026 poprzednie testy (164 przypadki,
także benchmark i analiza); powody zmian opisuje sekcja [[#Decyzje]].

Uruchomienie z katalogu głównego (`pyproject.toml`, `[tool.pytest.ini_options]`: `src/` jest
na ścieżce, więc działa też bez `pip install -e .`):

```powershell
python -m pytest              # cały zestaw, ok. 9 s
python -m pytest --cov        # pokrycie biblioteki (.coveragerc)
python -m pytest tests/test_glee.py
```

Stan na 2.12.2026: **76 funkcji testowych, 535 przypadków** (521 zaliczonych, 7 pominiętych,
7 oczekiwanych porażek: [[#Znaleziony błąd]]), pokrycie **96%** biblioteki
(1586 instrukcji; każdy moduł ≥ 90%: `glee`, `registry`, `voting` 100%, najmniej
`validation` 90%, `ib_pruning` 92%, `hyper` 93%, `own` 93%). Wymaganie: [[Wymagania#NF-02 — Pokrycie kodu ≥ 50% ✅]].

## Skąd biorą się wartości oczekiwane

| Znak | Źródło | Przykład |
|---|---|---|
| **SK** | publiczne API scikit-learn: `predict` każdego drzewa, `rf.predict`, `rf.predict_proba`, `rf.estimators_samples_` | predykcja metody = hard voting pierwszych `n_used` drzew sklearn |
| **MAT** | wzór lub definicja z artykułu metody policzona gotowym rozkładem scipy (`betabinom`, `dirichlet_multinomial`, `hypergeom`, `binomtest`, `norm`, `t`) albo przegląd wszystkich przypadków | tablica IB = najmniejsze `t1`, przy którym rozkład beta-dwumianowy daje P(wygrana) ≥ `pi` |
| **RĘK** | mały przypadek policzony ręcznie, rachunek w komentarzu testu | `p_same((1, 0), T=3) = 5/6` |
| **DOK** | wartość zapisana w dokumentacji lub artykule | nazwy metod z [[Konfiguracja]], 15/30/45 głosów z artykułu GLEE |
| **STAT** | gwarancja, którą deklaruje metoda, z marginesem 3σ rozkładu dwumianowego | zgodność z pełnym lasem ≥ `pi − 3·sqrt(pi(1−pi)/n)` |

Funkcje pomocnicze odniesienia (`conftest.py`) korzystają tylko z API scikit-learn:
`tree_preds`, `tree_probas`, `reg_tree_outputs`, `vote_counts`, `prefix_votes`,
`hard_vote`, `oob_mask` (z publicznego `rf.estimators_samples_`; biblioteka czyta prywatne
`rf._get_estimators_indices`), `binomial_slack`.

## conftest.py — dane

| Fixture | Co to jest | Dlaczego taki |
|---|---|---|
| `binary` | 2 klasy, etykiety `"neg"`, `"pos"` | indeks klasy zamiast etykiety ma inny typ |
| `three` | 3 klasy, etykiety `3, 7, 10` | indeksy 0, 1, 2 nie są etykietami |
| `five` | 5 klas | tylko błędy rozmiaru (brak tablicy IB L5, za dużo stanów HYPER) |
| `regression` | `make_regression`, las `max_depth=5` | metody regresyjne |

Wszystkie lasy mają `T = 51` drzew, a dane `flip_y = 0.05` (część próbek z niepewnym głosowaniem, więc metody naprawdę przerywają w różnych miejscach).

## test_contract.py — kontrakt wszystkich metod

Każda metoda (23 warianty klasyfikacyjne i 7 regresyjnych: `full_voting`, `rf_sklearn`, IB
z `multiclass=2` i kolejnościami, HYPER z `calib="val"`, `multiclass=2`,
`rivals="identified"`, `_mass`, `_bal`, GLEE hard / soft / exact, MARGIN*, OWN, OWN z GLEE,
IBREG, GLEEREG, OWNREG) jest opisana jedną fabryką, a każda fabryka przechodzi wszystkie
testy.

| Test | Wejście → oczekiwane | Wykrywa |
|---|---|---|
| `test_output_types` | `y` kształtu `(n,)`, typ i wartości z `rf.classes_`; `n_used` całkowite w `[1, T]`; regresja: skończone `float` | indeks zamiast etykiety, `n_used` = 0 lub > T |
| `test_proba_output` | `(n, l)`, ≥ 0, wiersze sumują się do 1, argmax = `y` | złe kolumny lub normalizacja |
| `test_online_equals_batch` | `predict_one` / `predict_proba_one` = wynik batch (spójność, nie odniesienie) | rozjazd pętli skalarnej i wektorowej |
| `test_input_formats` | lista list, float64, układ Fortrana, `DataFrame` → to samo co float32 | wejście, które psuje `tree_.apply` |
| `test_bad_shape` | zła liczba cech, 1-D, 3-D, `predict_one` z `(n_cech,)` → `ValueError` | ciche śmieci (FastTree nie waliduje) |
| `test_input_not_mutated` | `X` bez zmian po predykcji | konwersja w miejscu |
| `test_empty_input` | `(0, n_cech)` → puste wyniki | wyjątek przy pustej partii |
| `test_*_rejects_*` | metoda klasyfikacyjna na lesie regresyjnym i odwrotnie → `ValueError` | uczenie na złym lesie |

## test_fit_inputs.py — czego wymaga fit

| Test | Oczekiwane | Wykrywa |
|---|---|---|
| `test_oob_needs_train_data`, `test_margin_needs_train_labels`, `test_regression_oob_needs_train_data`, `test_delta_std_needs_y_train` | brak danych → `ValueError` z nazwą brakującego argumentu | `None` wpadające głęboko w kod |
| `test_train_rows_must_match_forest` (+ regresja) | `X_test` zamiast `X_train` → `ValueError` | kalibracja out-of-bag na złych wierszach (po cichu złe a priori) |
| `test_no_bootstrap` | las bez bootstrapu → `ValueError` | „out-of-bag” bez sensu |
| `test_val_needs_val_set`, `test_margin_val_needs_labels`, `test_val_wrong_features` | `calib="val"` bez zbioru walidacyjnego lub z innymi kolumnami → `ValueError` | cichy powrót do out-of-bag |
| `test_hyper_too_many_states` / `test_hyper_top2_works_on_five` | 5 klas: `52⁴ > MAX_CELLS` → `ValueError` z podpowiedzią `multiclass`; podpowiedź działa | brak pamięci zamiast komunikatu |
| `test_ib_missing_table`, `test_ib_table_for_other_forest` | brak tablicy L5 → `FileNotFoundError` z `generate_table`; tablica L2 na 3 klasach → `ValueError` | tablica innego lasu |

## test_params.py — parametry, rejestr, nazwy

- `test_invalid_params` (DOK, 37 przypadków): wartości spoza zakresów z [[Konfiguracja]]
  (`pi`, `order`, `multiclass`, `calib`, `interval`, `voting`, `rule`, `ranking`, `lam`,
  `rivals`, `delta` / `delta_std`, `t_min`, `calibrate`, `nu0`) → `ValueError`;
  `test_boundary_params_accepted`: granice (`pi = 1`, `lam = 0` i `1`, `calibrate = True` /
  `False`) są przyjmowane. Wykrywa literówkę w configu, która cicho uruchamia inny wariant.
- `test_default_names` (DOK, 26 przypadków): nazwy z przykładów w [[Konfiguracja]]
  i `docs/metody/`, np. `GLEE_pi98_rand`, `HYPER_pi98_top2_mass_val_rand`,
  `HYPER_pi98_top3_id`, `MARGINWC_k2_norm`, `OWN_lam0.5_pi98_glee`,
  `OWNREG_nuEB_pi98_ds0.05`.
- `test_build_method`, `test_registry_covers_specs`, `test_build_method_errors`,
  `test_method_type_outside_registry`: każdy klucz `METHOD_TYPES` buduje swoją klasę
  z przekazanymi parametrami (`enabled` pomijane); nieznany typ i literówka w kluczu →
  `ValueError`; `method_type` odwraca `build_method`. Nowy klucz w rejestrze bez przypadku
  w teście kończy się błędem.
- `test_params_json_identity`, `test_params_json_values`: te same parametry podane
  pozycyjnie / nazwą / jako skalar numpy dają ten sam JSON (dosłowny słownik z sygnatury);
  `name` nie należy do JSON; ścieżka → posix, tablica progów → `null`.

## test_shared.py — FastTree i wyniki wspólne

| Test | Odniesienie | Wykrywa |
|---|---|---|
| `test_fast_tree_equals_sklearn`, `test_fast_reg_tree_equals_sklearn` | SK: każde drzewo, `predict` / `predict_proba` na wejściu float64 | rozjazd progów float32, zła mapa liść → klasa |
| `test_full_voting_and_sklearn_rf`, `test_full_averaging_equals_rf_predict` | SK: hard voting wszystkich drzew, `rf.predict`, `rf.predict_proba` | błąd metod odniesienia benchmarku |
| `test_shared_results_readonly` | zapis do `Hyper.threshold`, predykcji out-of-bag, `ranking_order` → `ValueError` | metoda psująca kalibrację innej |
| `test_cache_invalidated_on_refit` | SK: ten sam obiekt lasu nauczony ponownie = świeży las z tym seedem | nieaktualna pamięć podręczna (`forest_memo`, `fast_trees`) |

## test_ib_pruning.py — IB

- `test_p_same_hand` (RĘK): `T = 3`, głosy `(1, 0)` → 5/6 (pozostałe 2 głosy
  BetaBin(2, 2, 1)), `(2, 0)` → 1, `(1, 1)` → 1/2.
- `test_shipped_binary_table` (MAT): każda komórka `T51_L2_pi95` = najmniejsze `t1`
  z P(wygrana) ≥ 0,95 z `betabinom`; `test_shipped_three_class_table` (MAT): 25 stanów
  `T51_L3_pi95` z `dirichlet_multinomial`. Wykrywa uszkodzoną lub nieaktualną tablicę.
- `test_generate_table_small` (MAT): `generate_table(T=11, l=2, pi=0.9)` do `tmp_path`
  = odniesienie; `IBPruning(table=...)` czyta `pi`; ta tablica na lesie `T = 51` → błąd.
- `test_shipped_table_names` (DOK): dla każdego pliku w `tables/` nazwa → `table_path` →
  ten sam plik, zawartość ma te same `T`, `l`, `pi` (także `99.5`).
- `test_ib_end_to_end` (SK + MAT, 2 i 3 klasy): predykcja = głosowanie pierwszych `n_used`
  drzew; w chwili stopu P ≥ `pi`, jedno drzewo wcześniej P < `pi` (stop dokładnie
  w pierwszym dozwolonym miejscu); średnie `n_used < 0,9 T`.
- `test_multiclass_equivalences` (MAT): przy `k = l` reguła top-k = pełna.

## test_hyper_own.py — HYPER i OWN

- `test_hyper_table_brute_force` (MAT, `T` = 8 i 9, dwa a priori, dwa `pi`): P* liczone
  wprost (a priori × prawdopodobieństwo hipergeometryczne, stany niemożliwe i przesądzone)
  = `hyper_table` (programowanie dynamiczne). Parzyste `T` jest konieczne: tylko wtedy pełny
  las może mieć remis.
- `test_hyper_degenerate_prior` (RĘK): a priori „las jednomyślny” → stop po 1 drzewie,
  predykcja = głos pierwszego drzewa.
- `test_urn_composition`: skład urny sumuje się do `T`, odchylenie od proporcji < 1.
- `test_own_lam0_equals_ib` (MAT): `lam = 0` (jednostajne a priori) = IB na 2 i 3 klasach —
  dwa różne algorytmy, te same decyzje; `test_own_lam1_equals_hyper`: `lam = 1` = HYPER
  (razem wykrywają zamianę `lam` i `1 − lam`).
- `test_own_glee_is_or` (definicja): `n_used` OWN z GLEE = min(OWN, GLEE). Parametry
  (`pi = 0.99`, `pi_glee = 0.95`, `min_votes = 8`) dobrane tak, żeby każda reguła była
  szybsza dla ponad 100 próbek; test to sprawdza, bo przy domyślnych GLEE nigdy nie
  wyprzedzało OWN i równość sprawdzałaby tylko OWN.
- `test_prefix_and_guarantee` (SK + STAT, 10 wariantów): predykcja i rozkład = głosy
  pierwszych `n_used` drzew; zgodność z pełnym lasem ≥ `pi − 3σ`; `n_used < 0,9 T`.

## test_glee.py — GLEE

- `test_min_votes_from_paper` (DOK): 15 / 30 / 45 dla α = 1e-2 / 1e-3 / 1e-4.
- `test_exact_interval` (MAT): tablica `interval="exact"` = jednostronny `binomtest`.
- `test_wald_interval` (MAT, `T` = 50 i 51, z poprawką i bez, jedno- i dwustronnie):
  reguła Walda z artykułu zapisana wprost.
- `test_fpc_hand` (RĘK): 26 : 25 przy `T = 51` → stop tylko z poprawką; 25 : 25 przy
  `T = 50` → remis nie jest wygraną.
- `test_exact_min_trees` (RĘK): 0,5⁶ < 0,02 ≤ 0,5⁵ → najmniej 6 drzew (i tyle osiąga).
- `test_glee_end_to_end` (SK + MAT): predykcja z pierwszych `n_used` drzew, `n_used ≥ 15`,
  reguła spełniona w chwili stopu i niespełniona drzewo wcześniej.
- `test_soft_voting` (SK): rozkład = średnia `predict_proba` pierwszych `n_used` drzew.
- `test_random_order` (SK): każde drzewo pytane najwyżej raz (głosy ≤ głosy pełnego lasu),
  po `T` drzewach wynik pełnego lasu, seed daje powtarzalność, inny seed inne `n_used`,
  `reset_rng` powtarza losowania.

## test_margin.py — MARGIN

Odniesienie: głosy out-of-bag z `rf.estimators_samples_` (próbki z ≥ 2 takimi głosami).
- `test_margin_n_star` (SK + wzór z artykułu): `N* = ⌈T(μ + kσ)⌉` w `[1, T]`, duże `k` → `T`.
- `test_margin_norank_prediction`, `test_ranking_accuracy` (SK): głosuje `N*` pierwszych
  drzew lasu / rankingu trafności out-of-bag liczonego w teście.
- `test_ranking_mean_d_m` (SK): ranking nierosnący wg spadku marginesu liczonego wprost
  dla każdego drzewa.
- `test_marginpi_val` (SK): `N*` = najmniejsze `n`, od którego zgodność na zbiorze
  walidacyjnym ≥ `pi` dla każdego `n' ≥ n`.
- `test_trees_needed_brute_force` (MAT): wszystkie podzbiory drzew dla `T = 7`.
- `test_quantile_hand` (RĘK): kwantyl 0,98 ze 100 liczb = 98 (pułapka 0,98·100).
- `test_worst_case_quantile_val` (RĘK: przy `m = T` potrzeba `T − L + 1` drzew),
  `test_worst_case_normal` (SK), `test_set_k_and_pi_without_refit` (spójność).

## test_regression.py — regresja

Odniesienie: wzory `c[t]` i `σ_t` z [[Metody regresyjne]], odchylenia liczone przez numpy.
- `test_rule_by_definition` (SK + DOK, IBREG i GLEEREG, `calibrate="none"`): predykcja =
  średnia pierwszych `n_used` wyjść; `c·σ ≤ delta` w chwili stopu i `> delta` dla każdego
  dozwolonego wcześniejszego `t`.
- `test_own_reg_prior_and_rule` (SK + DOK): `sigma0²` = mediana wariancji out-of-bag;
  reguła z a priori.
- `test_fit_variance_prior_recovers_truth` (MAT): dane z modelu metody (ν₀ = 8,
  σ₀² = 2) → estymator odzyskuje parametry z dokładnością 15%.
- `test_calibrated_guarantee` (STAT, 4 warianty): odsetek `|y − rf.predict| > delta`
  ≤ `1 − pi + 3σ` przy średnim `n_used < 0,6 T`.
- `test_calibration_needed_and_sufficient` (STAT, własna symulacja ścieżek normalnych):
  z poziomem `pi` błąd w chwili stopu przekracza `1 − pi`, z `pi_adj` się mieści.
- `test_random_order_regression` (SK): po `T` drzewach `rf.predict`, seed daje powtarzalność.

## Znaleziony błąd

`test_empty_input` wykrył błąd: metody z `order="random"` (GLEE domyślnie, IB / HYPER /
OWN / regresja z `_rand`) przy pustej macierzy próbek kończą się `IndexError`
w `TreeOrder._ask_trees` (`base.py`, indeks `tree_ids[0]` pustej tablicy). Kod biblioteki
nie został zmieniony w tej gałęzi; 7 przypadków ma `xfail(strict=True)`, więc po naprawie
test zgłosi XPASS i wyjątek w teście trzeba usunąć.

## Sprawdzenie mutacyjne

Żeby testy nie przechodziły „przypadkiem”, do biblioteki wstrzykiwano po jednym znanym
błędzie, uruchamiano wskazane testy i przywracano plik. Wszystkie 23 błędy zostały
wykryte:

| Błąd wstrzyknięty | Wykrył |
|---|---|
| `n_used` o 1 za mało | `test_ib_end_to_end` |
| indeks klasy zamiast etykiety | `test_output_types` |
| cechy niezgodne z aktywnymi próbkami | `test_ib_end_to_end` |
| `>` zamiast `>=` w regule stopu | `test_ib_end_to_end` |
| brak kontroli kształtu | `test_bad_shape` |
| wynik wspólny nie tylko do odczytu | `test_shared_results_readonly` |
| pamięć drzew po ponownym uczeniu | `test_cache_invalidated_on_refit` |
| zamiana `lam` i `1 − lam` | `test_own_lam0_equals_ib` |
| HYPER: „przesądzone” przy remisie | `test_hyper_table_brute_force` (`T = 8`) |
| GLEE: `≥ 0,5` zamiast `> 0,5` | `test_wald_interval` (`T = 50`) |
| GLEE: minimum 10 zamiast 15 | `test_min_votes_from_paper` |
| GLEE: bez poprawki na populację | `test_wald_interval` |
| MARGIN: `floor` zamiast `ceil` | `test_margin_n_star` |
| MarginPi: `N*` o 1 za mało | `test_marginpi_val` |
| `trees_needed` o 1 za mało | `test_trees_needed_brute_force` |
| `rf_sklearn`: argmin | `test_full_voting_and_sklearn_rf` |
| regresja batch: próg z indeksem `t − 1` | `test_rule_by_definition` |
| regresja online: próg z indeksem `t − 1` | `test_online_equals_batch` |
| OWNREG: średnia zamiast mediany | `test_own_reg_prior_and_rule` |
| regresja bez kalibracji | `test_calibration_needed_and_sufficient` |
| t-Student: `t` zamiast `t − 1` stopni swobody | `test_rule_by_definition` |
| tablica IB z innym `pi` | `test_shipped_binary_table` |
| rejestr nie pomija `enabled` | `test_build_method` |

Pierwsze sprawdzenie wykazało 3 luki, uzupełnione testami: dwa błędy dotyczą remisu
w pełnym lesie, możliwego tylko przy parzystym `T` (testy miały wyłącznie `T` nieparzyste),
a brak kalibracji regresji nie był widoczny na danych testowych (dodana symulacja).

## Decyzje

**Zakres: tylko biblioteka.** Testowana jest wyłącznie biblioteka `quick_inference`, czyli
to, co instaluje `pip install`. Poza zakresem są `benchmark/` (pętla, zapis Parquet, config),
`analysis/` i `data_generate/`: to narzędzia badawcze uruchamiane z repozytorium, a ich
poprawność sprawdza porównanie wyników przed i po zmianie
([[Decyzje projektowe#Pakiet quick_inference]]). Nie jest też sprawdzana wewnętrzna budowa
symulacji ścieżek kalibracji: liczy się jej efekt, czyli gwarancja błędu
(`test_calibrated_guarantee`, `test_calibration_needed_and_sufficient`).

**Pokrycie mierzone na bibliotece.** `.coveragerc` obejmuje tylko `src/quick_inference`.
Liczba dla całego repozytorium mieszałaby testowany kod z kodem celowo nietestowanym
i nie mówiłaby nic o jakości testów biblioteki.

**Wartość oczekiwana nigdy z testowanego kodu.** Testy nie zapisują wyników metody
jako wzorca (bez „snapshotów”): taki test przechodzi także wtedy, gdy wzorzec utrwalił
błąd. Każda wartość ma jedno ze źródeł SK / MAT / RĘK / DOK / STAT (tabela wyżej).
Gdy test nie przechodzi, nie zmienia się oczekiwania, tylko sprawdza odniesienie,
a błąd biblioteki jest zgłaszany (jak [[#Znaleziony błąd]]).

**scikit-learn jako niezależne odniesienie.** Biblioteka liczy głosy przez własne
`FastTree` i prywatne atrybuty lasu; testy liczą je przez `predict` każdego drzewa
i publiczne `rf.estimators_samples_`. Ten sam błąd nie może się więc pojawić po obu
stronach porównania.

**Test „przedrostka”.** Najmocniejsze sprawdzenie metod sekwencyjnych: przy kolejności
lasu predykcja musi być głosowaniem dokładnie pierwszych `n_used` drzew sklearn, a reguła
stopu (policzona w teście ze wzoru) spełniona w chwili stopu i niespełniona drzewo
wcześniej. Wykrywa naraz błędy pętli (`n_used`, zbiór aktywnych próbek, etykiety)
i progów.

**„Naprawdę przerywa wcześnie”.** Każdy test zgodności z pełnym lasem sprawdza też, że
średnie `n_used` jest wyraźnie mniejsze od `T`, bo metoda, która pyta wszystkie drzewa,
spełnia każdą gwarancję zgodności. Z tego samego powodu testy pilnują, żeby przypadek był
nietrywialny (`1 < N* < T`, obie reguły OWN z GLEE coś wnoszą, część próbek regresji
doszła do `T`).

**Granice statystyczne z marginesem 3σ.** Gwarancje (zgodność ≥ `pi`, błąd regresji
≤ `1 − pi`) są sprawdzane na ok. 200–270 próbkach testowych z marginesem
`3·sqrt(pi(1−pi)/n)`. Dane i ziarna są stałe, więc wynik jest powtarzalny (bez
„migających” testów); margines chroni przed fałszywym alarmem przy zmianie danych.

**Spójność tylko jako uzupełnienie.** `test_online_equals_batch` i
`test_set_k_and_pi_without_refit` porównują dwie ścieżki kodu biblioteki. Wykrywają rozjazd,
ale nie wspólny błąd, więc żadna metoda nie jest testowana wyłącznie nimi.

**Jeden kontrakt dla wszystkich metod.** `test_contract.py` opisuje każdą metodę jedną
fabryką; nowa metoda dostaje wszystkie testy wejścia i wyjścia po dopisaniu jednej linii
([[Dodawanie metody]]). Testy z odniesieniem są osobno, w plikach metod.

**Małe lasy, nieparzyste T, nietypowe etykiety.** `T = 51` liczy się szybko i ma tablice
IB w pakiecie; nieparzyste `T` wyklucza remis w pełnym lesie binarnym ([[Ograniczenia]]).
Tam, gdzie remis jest istotą reguły, testy dodają parzyste `T` (8, 50). Etykiety `"neg"/"pos"`
i `3, 7, 10` ujawniają pomyłkę indeks / etykieta.

**Szybkość.** Lasy i dane są fixture'ami sesji, a metody w `test_contract.py` uczone raz na
parę (metoda, zbiór). Cały zestaw liczy się ok. 9 s, więc można go uruchamiać po każdej
zmianie.

**Ostrzeżenia jako błędy, bez sieci i plików danych.** `filterwarnings =
error::RuntimeWarning` zamienia np. dzielenie przez zero w błąd testu. Testy nie pobierają
danych i nie czytają `data/`; jedyne pliki to tablice IB z pakietu i tablica tymczasowa
w `tmp_path`.

**Sprawdzenie mutacyjne.** Pokrycie mówi tylko, że linia się wykonała, a nie że błąd w niej
zostałby wykryty. Dlatego testy zostały sprawdzone wstrzykiwaniem błędów (tabela wyżej);
przy dodawaniu testów warto powtórzyć to dla nowego kodu.
