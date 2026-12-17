---
tags: [index, testy]
źródło: tests/
---

# Testy — `tests/`

Testy sprawdzają **wejście i wyjście biblioteki `quick_inference`** (`src/quick_inference/`).
Każda wartość oczekiwana pochodzi ze źródła niezależnego od testowanego kodu, a każdy test
ma wskazany błąd, który wykrywa. Zestaw jest celowo mały: zostały tylko najważniejsze testy,
czyli sprawdzenie reguły stopu każdej metody z odniesieniem i kontrakt online / batch
([[#Decyzje]]).

Uruchomienie z katalogu głównego (`pyproject.toml`, `[tool.pytest.ini_options]`: `src/` jest
na ścieżce, więc działa też bez `pip install -e .`):

```powershell
python -m pytest              # cały zestaw, ok. 4 s
python -m pytest --cov        # pokrycie biblioteki (.coveragerc)
python -m pytest tests/test_glee.py
```

Stan na 2.12.2026: **18 funkcji testowych, 43 przypadki** (wszystkie zaliczone), pokrycie
**73%** biblioteki (1586 instrukcji; najwięcej `__init__` 100%, `calibration` i `oob` 92%,
`regression` i `base` 84%; najmniej `validation` 26%, `own_regression` 54%, `glee` 56%,
`ib_pruning` 59%, `hyper` 62%). Wymaganie: [[Wymagania#NF-02 — Pokrycie kodu ≥ 50% ✅]].

## Skąd biorą się wartości oczekiwane

| Znak | Źródło | Przykład |
|---|---|---|
| **SK** | publiczne API scikit-learn: `predict` każdego drzewa, `rf.predict`, `rf.predict_proba`, `rf.estimators_samples_` | predykcja metody = hard voting pierwszych `n_used` drzew sklearn |
| **MAT** | wzór lub definicja z artykułu metody policzona gotowym rozkładem scipy (`betabinom`, `dirichlet_multinomial`, `hypergeom`, `norm`, `t`) albo przegląd wszystkich przypadków | P(wygrana lidera) w IB z rozkładu beta-dwumianowego |
| **DOK** | wzór zapisany w dokumentacji | `c[t]` i `σ_t` z [[Metody regresyjne]] |
| **STAT** | gwarancja, którą deklaruje metoda, z marginesem 3σ rozkładu dwumianowego | zgodność z pełnym lasem ≥ `pi − 3·sqrt(pi(1−pi)/n)` |

Funkcje pomocnicze odniesienia (`conftest.py`) korzystają tylko z API scikit-learn:
`tree_preds`, `reg_tree_outputs`, `vote_counts`, `prefix_votes`, `hard_vote`, `oob_mask`
(z publicznego `rf.estimators_samples_`; biblioteka czyta prywatne
`rf._get_estimators_indices`), `binomial_slack`.

## conftest.py — dane

| Fixture | Co to jest | Dlaczego taki |
|---|---|---|
| `binary` | 2 klasy, etykiety `"neg"`, `"pos"` | indeks klasy zamiast etykiety ma inny typ |
| `three` | 3 klasy, etykiety `3, 7, 10` | indeksy 0, 1, 2 nie są etykietami |
| `regression` | `make_regression`, las `max_depth=5` | metody regresyjne |
| `bagging_binary` | bagging `Pipeline(StandardScaler, LogisticRegression)`, etykiety `"neg"`, `"pos"` | członkowie [[trees#FastNet]] zamiast drzew |
| `bagging_three` | bagging `Pipeline(StandardScaler, MLPClassifier((8,)))`, etykiety `3, 7, 10`, klasa `3` ma dwie próbki uczące | 12 z 51 członków nie zna klasy o indeksie 0: ich indeksy klas nie są indeksami zespołu |

Wszystkie lasy i baggingi mają `T = 51` członków (bagging: `max_features = 0.7`), a dane `flip_y = 0.05` (część próbek z niepewnym głosowaniem, więc metody naprawdę przerywają w różnych miejscach).

## test_contract.py — kontrakt metod

Każda metoda jest opisana jedną fabryką, a każda fabryka przechodzi oba testy. Fabryki to
po jednym przedstawicielu każdej ścieżki kodu: IB (`SequentialPruning`), MarginPi
(`FixedVoting`) na zbiorze `three` i GLEEREG (pętla regresyjna), a także SOFTMAX
(kalibracja OOB) i SOFTMAX z `voting = "soft"` (pętla soft) na `binary` i `three`. IB,
MarginPi i SOFTMAX (hard) przechodzą też oba testy na `bagging_binary` i `bagging_three`.

| Test | Wejście → oczekiwane | Wykrywa |
|---|---|---|
| `test_output_types` | `y` kształtu `(n,)`, typ i wartości z `rf.classes_`; `n_used` całkowite w `[1, T]`; regresja: skończone `float` | indeks zamiast etykiety, `n_used` = 0 lub > T |
| `test_online_equals_batch` | `predict_one` / `predict_proba_one` = wynik batch (spójność, nie odniesienie) | rozjazd pętli skalarnej i wektorowej |

## test_params.py — rejestr i tożsamość wiersza

- `test_build_method`, `test_registry_covers_specs`: każdy klucz `METHOD_TYPES` buduje
  swoją klasę z przekazanymi parametrami (`enabled` pomijane), a `method_type` odwraca
  `build_method`. Nowy klucz w rejestrze bez przypadku w teście kończy się błędem.
- `test_params_json_identity`: te same parametry podane pozycyjnie / nazwą / jako skalar
  numpy dają ten sam JSON (dosłowny słownik z sygnatury); `name` nie należy do JSON.
  Wykrywa zmianę tożsamości wiersza, na której opiera się `--resume`.

## test_shared.py — FastTree i metody odniesienia

| Test | Odniesienie | Wykrywa |
|---|---|---|
| `test_fast_tree_equals_sklearn` | SK: każde drzewo, `predict` / `predict_proba` na wejściu float64 | rozjazd progów float32, zła mapa liść → klasa |
| `test_full_voting_and_sklearn_rf`, `test_full_averaging_equals_rf_predict` | SK: hard voting wszystkich drzew, `rf.predict`, `rf.predict_proba` | błąd metod odniesienia benchmarku (i FastTree drzew regresyjnych) |

## test_bagging.py — bagging modeli liniowych i MLP

Odniesienie: publiczne `predict` każdego członka na jego kolumnach
(`estimators_features_`, wejście zaokrąglone do `float32` jak w bibliotece:
`conftest.member_preds`) i `estimators_samples_` (`oob_mask`).

| Test | Odniesienie | Wykrywa |
|---|---|---|
| `test_fast_net_equals_member_predict` | SK: `predict` członka; LR (z i bez skalera), LinearSVC, MLP relu / tanh 2 warstwy / logistic, 2 klasy i 3 klasy z rzadką klasą 0 | brak mapy klas, skalera, rozwinięcia cech, aktywacji, zły znak przy dwóch klasach |
| `test_fast_net_repeated_features` | jak wyżej, `bootstrap_features=True` | nadpisanie zamiast sumy wag powtórzonej cechy |
| `test_full_voting_on_bagging` | ręczne zliczenie `predict` członków | `fast_trees` baggingu, etykiety zespołu |
| `test_oob_votes_on_bagging` | głosy członków spoza `estimators_samples_` | indeksy OOB z `_get_estimators_indices` baggingu (pary cechy / próbki) |
| `test_soft_voting_refuses_bagging` | `ValueError` w `fit` | SOFTMAX soft, GLEE soft, `rf_sklearn` liczące na członkach bez liści |
| `test_fast_net_refuses_unsupported_member` | `ValueError` | SVC z jądrem, Pipeline z innym skalerem |

## test_ib_pruning.py — IB

- `test_ib_end_to_end` (SK + MAT, 2 i 3 klasy): predykcja = głosowanie pierwszych `n_used`
  drzew; w chwili stopu P(wygrana) ≥ `pi` z `betabinom` / `dirichlet_multinomial`, jedno
  drzewo wcześniej P < `pi` (stop dokładnie w pierwszym dozwolonym miejscu, więc sprawdza
  też tablice z pakietu); średnie `n_used < 0,9 T`.

## test_hyper_own.py — HYPER i OWN

- `test_hyper_table_brute_force` (MAT, `T = 8`, a priori z zerami, `pi = 0,95`): P* liczone
  wprost (a priori × prawdopodobieństwo hipergeometryczne, stany niemożliwe i przesądzone)
  = `hyper_table` (programowanie dynamiczne). Parzyste `T` jest konieczne: tylko wtedy pełny
  las może mieć remis.
- `test_own_lam0_equals_ib` (MAT): `lam = 0` (jednostajne a priori) = IB na 2 i 3 klasach —
  dwa różne algorytmy, te same decyzje.
- `test_prefix_and_guarantee` (SK + STAT; HYPER na 2 i 3 klasach, OWN na 3): predykcja
  i rozkład = głosy pierwszych `n_used` drzew; zgodność z pełnym lasem ≥ `pi − 3σ`;
  `n_used < 0,9 T`.

## test_glee.py — GLEE

- `test_glee_end_to_end` (SK + MAT, 2 i 3 klasy): predykcja z pierwszych `n_used` drzew,
  `n_used ≥ 15`, reguła Walda z artykułu (z poprawką na populację skończoną) spełniona
  w chwili stopu i niespełniona drzewo wcześniej.

## test_margin.py — MARGIN

Odniesienie: głosy out-of-bag z `rf.estimators_samples_` (próbki z ≥ 2 takimi głosami).
- `test_margin_n_star` (SK + wzór z artykułu): `N* = ⌈T(μ + kσ)⌉` w `[1, T]`, duże `k` → `T`.
- `test_trees_needed_brute_force` (MAT): wszystkie podzbiory drzew dla `T = 7` (podstawa
  MarginPi i MarginWorstCase).

## test_softmax.py — SOFTMAX

Odniesienie: przewaga z `logit(pi)` policzona ręcznie, `scipy.special.softmax`,
pierwiastki `scipy.optimize.brentq`, dystrybuanta `scipy.stats.binom` i naiwna symulacja
stopu (wektorowo po próbkach, softmax ze scipy) dla wszystkich progów `beta` znalezionych
przez `brentq`.
- `test_fixed_beta_binary_lead` (SK + ręcznie, `beta` = 1 i 0,5, `pi = 0,95`): predykcja =
  hard voting pierwszych `n_used` drzew; w chwili stopu przewaga ≥ 3 (6), drzewo wcześniej
  < 3 (6).
- `test_fixed_beta_multiclass_rule` (SK + MAT, 3 klasy): softmax lidera ≥ `pi` w chwili
  stopu, < `pi` drzewo wcześniej.
- `test_min_beta_root` (MAT): `min_beta` = pierwiastek z `brentq` dla 200 losowych stanów
  4 klas i stanów z równymi rywalami, remis → `inf`, dwie klasy → `logit(pi) / d`.
- `test_calibrate_beta_by_hand` (ręcznie): trzy próbki z remisem w pełnym głosowaniu i
  brakami `-1`, wynik tuż pod `ln 3`; same jednomyślne próbki → tuż nad `ln 3`.
- `test_calibrate_beta_brute_force` (MAT, 2–3 klasy, braki `-1`): zgodność naiwnej
  symulacji ≥ `pi` przy wybranej `beta` i każdym progu poniżej, a wynik jest ten sam co
  tuż pod pierwszym złym progiem (albo nad ostatnim).
- `test_val_calibration` (SK + MAT, `calib = "val"`, kolejność lasu i `shuffled`): ten sam
  warunek na trajektoriach walidacyjnych sklearn w kolejności odpytywania (permutacja
  `default_rng(seed).permutation(T)`), a predykcja na zbiorze walidacyjnym zgadza się z
  pełnym lasem na ≥ `pi` próbek.
- `test_cp_bound_definition` (MAT): `bound = "cp"` ⇔ `P(Binom(n, 1 − pi) ≤ d) ≤ 0,05`.
- `test_urn_trajectories_composition` (ręcznie): liczby kul różnią się od `T · udział`
  o mniej niż 1 i sumują do `T`.
- `test_parameter_checks`: `pi = 0,5` i `1`, `beta = 0`, `bound` przy stałej `beta`, zły
  `voting`; nazwa `SOFTMAX_pi98_soft`.

Soft voting (`voting = "soft"`). Odniesienie: `e.predict_proba` każdego drzewa sklearn
(`tree_probas` w conftest), `rf.estimators_samples_`, `rf.predict`. Pomocnicze funkcje
naiwnej symulacji (`naive_outcomes`, `breakpoints`, `assert_calibrated`) biorą wkład drzew
jako wektory: jedynki klas (`one_hot`) albo rozkłady klas liści.
- `test_fixed_beta_soft_rule` (SK + MAT, 2 i 3 klasy, stała `beta`): `S` = suma
  `predict_proba` pierwszych `n_used` drzew; predykcja = argmax `S`,
  `predict_proba_batch = S / n_used`, softmax(`beta S`) lidera ≥ `pi` w chwili stopu
  i < `pi` drzewo wcześniej.
- `test_calibrate_beta_soft_brute_force` (MAT, 2–4 klasy, braki `-1`): losowa tabela
  rozkładów (Dirichlet), warunek `assert_calibrated` na przewagach rzeczywistych.
- `test_calibrate_beta_scaled_brute_force` (MAT, 2–3 klasy, braki `-1`): wkład każdego
  drzewa zamieniony wprost na `średnia + scale (wektor − średnia)` z losowym
  `scale ∈ [1; 1,4]`; `assert_calibrated` na tych wektorach = kalibracja z `scale`.
- `test_urn_scale_restores_variance` (MAT): urna z `m = 3, 4, 6` drzew, każde `T/m` razy;
  po poprawce wariancja populacji urny = nieobciążona wariancja `m` wektorów ·
  `(T − 1)/T`; `m = 1` → 1.
- `test_val_calibration_soft` (SK + MAT, `calib = "val"`, kolejność lasu i `shuffled`,
  60 próbek walidacyjnych, bo przy przewagach rzeczywistych prawie każdy stan to osobny
  próg): `assert_calibrated` na trajektoriach `predict_proba`, a zgodność z `rf.predict`
  ≥ `pi`.
- `test_oob_leaf_ids` (SK): `-1` dokładnie tam, gdzie drzewo widziało próbkę, a wiersz
  tabeli = `e.predict_proba` próbki.
- `test_urn_leaf_trajectories_composition` (ręcznie): w kolumnie tylko jej liście OOB,
  każdy `⌊T/m⌋` albo `⌈T/m⌉` razy, razem `T`; kolumna bez OOB odpada; przy 20 ziarnach
  nadwyżka trafia do każdego z trzech liści; kolejność nieposortowana.

Fabryka `softmax_soft` w `test_contract.py` sprawdza online = batch dla pętli soft.

## test_regression.py — regresja

Odniesienie: wzory `c[t]` i `σ_t` z [[Metody regresyjne]], odchylenia liczone przez numpy.
- `test_rule_by_definition` (SK + DOK, archiwalny IBREG — reguła t-Studenta — i GLEEREG, `calibrate="none"`): predykcja =
  średnia pierwszych `n_used` wyjść; `c·σ ≤ delta` w chwili stopu i `> delta` dla każdego
  dozwolonego wcześniejszego `t`.
- `test_own_reg_prior_and_rule` (SK + DOK): `sigmaoob²` = mediana wariancji out-of-bag;
  reguła GLEE z wartością startową `t_oob · sigmaoob²`.
- `test_calibrated_guarantee` (STAT, OWNREG z `t_oob = 0`, `t_min = 10`, czyli GLEEREG z kalibracją najgorszego przypadku): odsetek `|y − rf.predict| > delta`
  ≤ `1 − pi + 3σ` przy średnim `n_used < 0,6 T`.

## Znany błąd bez testu

Metody z `order="random"` (GLEE domyślnie, IB / HYPER / OWN / regresja z `_rand`) przy
pustej macierzy próbek kończą się `IndexError` w `ActiveSet.predict` (`base.py`, indeks
`tree_ids[0]` pustej tablicy). Błąd nie jest naprawiony; do 2.12.2026 pilnował go test
`test_empty_input` z `xfail(strict=True)`, usunięty przy odchudzeniu zestawu.

## Sprawdzenie mutacyjne

Żeby testy nie przechodziły „przypadkiem”, do biblioteki wstrzykiwano po jednym znanym
błędzie, uruchamiano wskazane testy i przywracano plik (pełny zestaw, przed odchudzeniem:
23 z 23 wykryte). Po odchudzeniu część błędów nie ma już testu, który by je wykrył:

| Błąd wstrzyknięty | Wykrywa teraz |
|---|---|
| `n_used` o 1 za mało | `test_ib_end_to_end` |
| indeks klasy zamiast etykiety | `test_output_types` |
| cechy niezgodne z aktywnymi próbkami | `test_ib_end_to_end` |
| `>` zamiast `>=` w regule stopu | `test_ib_end_to_end` |
| zamiana `lam` i `1 − lam` | `test_own_lam0_equals_ib` |
| HYPER: „przesądzone” przy remisie | `test_hyper_table_brute_force` (`T = 8`) |
| MARGIN: `floor` zamiast `ceil` | `test_margin_n_star` |
| `trees_needed` o 1 za mało | `test_trees_needed_brute_force` |
| `rf_sklearn`: argmin | `test_full_voting_and_sklearn_rf` |
| regresja batch: próg z indeksem `t − 1` | `test_rule_by_definition` |
| regresja online: próg z indeksem `t − 1` | `test_online_equals_batch` |
| OWNREG: średnia zamiast mediany | `test_own_reg_prior_and_rule` |
| t-Student: `t` zamiast `t − 1` stopni swobody | `test_rule_by_definition` |
| rejestr nie pomija `enabled` | `test_build_method` |
| SOFTMAX: reguła z luzem `1/pi + 0,05` | `test_fixed_beta_binary_lead` |
| SOFTMAX: `min_beta` bez kroków Newtona | `test_min_beta_root` |
| SOFTMAX: próbka bez stopu liczona jako niezgodna | `test_calibrate_beta_by_hand` |
| SOFTMAX: ostatni zamiast pierwszego złego progu | `test_calibrate_beta_brute_force` |
| SOFTMAX: wynik na złym progu zamiast tuż pod nim | `test_calibrate_beta_brute_force` |
| SOFTMAX: Newton tylko dla stanów z różnymi przewagami rywali | `test_min_beta_root` |
| SOFTMAX: online z luzem `1/pi + 0,05` | `test_online_equals_batch` |
| SOFTMAX: kalibracja `val` w kolejności lasu przy `shuffled` | `test_val_calibration` |
| SOFTMAX: poziom `1 − CP_LEVEL` w granicy Cloppera-Pearsona | `test_cp_bound_definition` |
| SOFTMAX: remis pełnego głosowania → wyższy indeks | `test_calibrate_beta_by_hand` |
| SOFTMAX: urna o złym składzie | `test_urn_trajectories_composition` |
| SOFTMAX: wynik bez złego progu poniżej ostatniego | `test_calibrate_beta_by_hand` |
| SOFTMAX soft: `0,9 beta` w regule | `test_fixed_beta_soft_rule` |
| SOFTMAX soft: pełne głosowanie kalibracji jako hard voting liści | `test_calibrate_beta_soft_brute_force`, `test_val_calibration_soft` |
| SOFTMAX soft: zaokrąglone głosy w kalibracji | `test_calibrate_beta_soft_brute_force`, `test_val_calibration_soft` |
| SOFTMAX soft: nadwyżka urny zawsze dla pierwszego drzewa OOB | `test_urn_leaf_trajectories_composition` |
| SOFTMAX soft: urna gubi jedno drzewo | `test_urn_leaf_trajectories_composition` |
| SOFTMAX soft: identyfikatory liści bez przesunięcia drzewa | `test_oob_leaf_ids`, `test_val_calibration_soft` |
| SOFTMAX soft: kalibracja `val` w kolejności lasu przy `shuffled` | `test_val_calibration_soft` |
| SOFTMAX soft: online `n_used` o 1 za mało | `test_online_equals_batch` |
| SOFTMAX soft: poprawka urny bez czynnika `(T − 1)/T` | `test_urn_scale_restores_variance` |
| SOFTMAX soft: średnia poprawki po wszystkich krokach zamiast głosach próbki | `test_calibrate_beta_scaled_brute_force` |
| SOFTMAX soft: licznik głosów poprawki rośnie dla wszystkich próbek | `test_calibrate_beta_scaled_brute_force` |
| SOFTMAX soft: `scale` pominięte przy sumach | `test_calibrate_beta_scaled_brute_force` |
| FastNet: indeksy członka bez mapy na klasy zespołu | `test_fast_net_equals_member_predict` (`rare`), `test_output_types` |
| FastNet: skaler pominięty | `test_fast_net_equals_member_predict` |
| FastNet: wiersz `j` zamiast cechy `features[j]` | `test_fast_net_equals_member_predict` |
| FastNet: przypisanie zamiast sumy wag cechy | `test_fast_net_repeated_features` |
| FastNet: bez aktywacji między warstwami | `test_fast_net_equals_member_predict` (MLP) |
| FastNet: `z < 0` przy dwóch klasach | `test_fast_net_equals_member_predict` |
| bagging: OOB z `_get_estimators_indices` | `test_oob_votes_on_bagging` |
| bagging: brak `_require_trees` w SOFTMAX / GLEE / `rf_sklearn` | `test_soft_voting_refuses_bagging` |
| brak kontroli kształtu | — (usunięty `test_bad_shape`) |
| wynik wspólny nie tylko do odczytu | — (usunięty `test_shared_results_readonly`) |
| pamięć drzew po ponownym uczeniu | — (usunięty `test_cache_invalidated_on_refit`) |
| GLEE: `≥ 0,5` zamiast `> 0,5` | — (usunięty `test_wald_interval`, remis tylko przy `T = 50`) |
| GLEE: minimum 10 zamiast 15 | — (usunięty `test_min_votes_from_paper`) |
| GLEE: bez poprawki na populację | — (usunięty `test_wald_interval`) |
| MarginPi: `N*` o 1 za mało | — (usunięty `test_marginpi_val`) |
| regresja bez kalibracji | — (usunięty `test_calibration_needed_and_sufficient`) |
| tablica IB z innym `pi` | — (usunięty `test_shipped_binary_table`) |

Gdy któryś z tych fragmentów kodu się zmienia, warto przywrócić odpowiedni test z historii
git (commit `6c992bf` ma pełny zestaw).

## Decyzje

**Mały zestaw, ok. 70% pokrycia (2.12.2026).** Pełny zestaw (76 funkcji, 535 przypadków,
96% pokrycia) był za duży w utrzymaniu. Zostały testy, bez których błąd w wyniku metody
przeszedłby niezauważony: reguła stopu każdej metody z niezależnym odniesieniem (IB, HYPER,
OWN, GLEE, MARGIN, regresja), FastTree i metody odniesienia, kontrakt online / batch dla
każdej ścieżki kodu oraz rejestr i tożsamość wiersza wyników (`--resume`). Usunięte zostały:
walidacja parametrów i danych w `fit` (komunikaty błędów), nazwy metod, formaty wejścia,
pusta partia i zły kształt, oraz testy wariantów (`interval="exact"`, `voting="soft"`,
`order="random"`, `calib="val"`, rankingi MARGIN, MarginWorstCase, kalibracja regresji
symulacją, tablice IB z pakietu sprawdzane komórka po komórce). Koszt: część
wstrzykniętych błędów nie jest już wykrywana (tabela wyżej), a ścieżka zbioru walidacyjnego
w `calib_data.py` (funkcje `val_*`) jest prawie niepokryta.

**Zakres: tylko biblioteka.** Testowana jest wyłącznie biblioteka `quick_inference`, czyli
to, co instaluje `pip install`. Poza zakresem są `benchmark/` (pętla, zapis Parquet, config),
`analysis2/` i `data_generate/`: to narzędzia badawcze uruchamiane z repozytorium, a ich
poprawność sprawdza porównanie wyników przed i po zmianie
([[Decyzje projektowe#Pakiet quick_inference]]).

**Pokrycie mierzone na bibliotece.** `.coveragerc` obejmuje tylko `src/quick_inference`.
Liczba dla całego repozytorium mieszałaby testowany kod z kodem celowo nietestowanym
i nie mówiłaby nic o jakości testów biblioteki.

**Wartość oczekiwana nigdy z testowanego kodu.** Testy nie zapisują wyników metody
jako wzorca (bez „snapshotów”): taki test przechodzi także wtedy, gdy wzorzec utrwalił
błąd. Każda wartość ma jedno ze źródeł SK / MAT / DOK / STAT (tabela wyżej).
Gdy test nie przechodzi, nie zmienia się oczekiwania, tylko sprawdza odniesienie,
a błąd biblioteki jest zgłaszany.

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
spełnia każdą gwarancję zgodności.

**Granice statystyczne z marginesem 3σ.** Gwarancje (zgodność ≥ `pi`, błąd regresji
≤ `1 − pi`) są sprawdzane na ok. 200–270 próbkach testowych z marginesem
`3·sqrt(pi(1−pi)/n)`. Dane i ziarna są stałe, więc wynik jest powtarzalny (bez
„migających” testów); margines chroni przed fałszywym alarmem przy zmianie danych.

**Spójność tylko jako uzupełnienie.** `test_online_equals_batch` porównuje dwie ścieżki
kodu biblioteki. Wykrywa rozjazd, ale nie wspólny błąd, więc żadna metoda nie jest
testowana wyłącznie nim.

**Jeden kontrakt dla metod.** `test_contract.py` opisuje każdą metodę jedną fabryką; nowa
metoda dostaje testy wejścia i wyjścia po dopisaniu jednej linii ([[Dodawanie metody]]).
Testy z odniesieniem są osobno, w plikach metod.

**Małe lasy, nieparzyste T, nietypowe etykiety.** `T = 51` liczy się szybko i ma tablice
IB w pakiecie; nieparzyste `T` wyklucza remis w pełnym lesie binarnym ([[Ograniczenia]]).
Tam, gdzie remis jest istotą reguły, testy dodają parzyste `T` (8). Etykiety `"neg"/"pos"`
i `3, 7, 10` ujawniają pomyłkę indeks / etykieta.

**Szybkość.** Lasy i dane są fixture'ami sesji, a metody w `test_contract.py` uczone raz na
parę (metoda, zbiór). Cały zestaw liczy się ok. 4 s, więc można go uruchamiać po każdej
zmianie.

**Ostrzeżenia jako błędy, bez sieci i plików danych.** `filterwarnings =
error::RuntimeWarning` zamienia np. dzielenie przez zero w błąd testu. Testy nie pobierają
danych i nie czytają `data/`; jedyne pliki to tablice IB z pakietu.

**Sprawdzenie mutacyjne.** Pokrycie mówi tylko, że linia się wykonała, a nie że błąd w niej
zostałby wykryty. Dlatego testy zostały sprawdzone wstrzykiwaniem błędów (tabela wyżej);
przy dodawaniu testów warto powtórzyć to dla nowego kodu.
