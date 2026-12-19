---
tags: [architektura, decyzje]
aliases: [Dlaczego kod wygląda tak]
---

# Decyzje projektowe: dlaczego kod wygląda tak, a nie inaczej

**Drzewa głosują indeksem klasy, nie etykietą.** `RandomForestClassifier` wewnętrznie
koduje `y` jako `0..l-1` i na tym uczy drzewa. Metody zliczają głosy po indeksach, a na
końcu `self.classes[votes.argmax()]` zamienia indeks na etykietę. Remis rozstrzyga
`argmax` (niższy indeks).

**`FastTree` zamiast `tree.predict`.** `tree.predict` ze scikit-learn przy każdym wywołaniu
waliduje wejście i zamienia je na `float32` — dla jednej próbki ok. 65 µs z 68 µs całego
wywołania. Metody z wczesnym stopem wołają drzewa pojedynczo, więc bez tego benchmark
mierzyłby głównie walidację. [[trees#FastTree]] liczy klasę każdego liścia raz i robi samo
zejście po drzewie (`tree_.apply`) + odczyt z tablicy; wyniki są identyczne
z `tree.predict`. `X` jest zamieniane na `float32` raz na predykcję. Z `FastTree` korzysta
też `rf_sklearn` (od 2026-12-02): soft voting z prawdopodobieństw liści daje ten sam wynik
co `rf.predict`, a `rf.predict` dla jednej próbki kosztował ok. 10× więcej przez walidację
i joblib, więc `speedup_vs_rf` w scenariuszu `online` mierzył głównie narzut wywołania
scikit-learn, a nie regułę głosowania ([[reference#SklearnRF]]).

**Własne głosowanie zamiast `rf.predict`.** `rf.predict` zawsze odpytuje wszystkie drzewa
i uśrednia prawdopodobieństwa. Żeby przerwać w połowie, trzeba iterować po drzewach samemu.
`full_voting` robi to samo bez przerywania, więc różnica czasu `full_voting` vs metoda
pokazuje czysty zysk z przerywania, a nie różnice implementacji.

**Kolejność drzew to `rf.estimators_`.** Model urny zakłada wymienialne głosy; drzewa lasu
są uczone niezależnie, więc ich kolejność jest losowa. Sortowanie po trafności złamałoby to
założenie ([[Opcje wspólne#order]]).

**Tablica liczona offline, nie w locie.** Progi IB zależą tylko od `(T, l, pi)`. Liczenie
rekurencji przy każdej predykcji byłoby za wolne, a odczyt z tablicy to O(1). Tablica progów
zamiast tablicy prawda/fałsz: dzięki monotoniczności o jeden wymiar mniej, dzięki
sortowaniu głosów — jedna „permutacja” klas i więcej trafień `lru_cache`.

**Wektorowa pętla batch.** Zamiast pętli po próbkach jest pętla po drzewach z malejącym
zbiorem aktywnych próbek: każde drzewo dostaje jednym wywołaniem wszystkie niezdecydowane
próbki. Pętle są wspólne dla IB, HYPER, GLEE, OWN ([[base#SequentialPruning]]); metody
różnią się tylko regułą stopu. Analogicznie [[base#FixedVoting]] dla `full_voting`
i MARGIN — ich czas różni się tylko liczbą drzew.

**Dane kalibracyjne w osobnych modułach.** HYPER, OWN i MARGIN kalibrują się na danych,
których drzewa nie widziały: [[calib_data]] (out-of-bag) albo [[calib_data#Zbiór walidacyjny]] (zbiór
walidacyjny). Oba dają dane w tym samym formacie, więc reszta metody się nie zmienia.

**Dwa tryby: `batch` i `online`.** Odpowiadają dwóm zastosowaniom (przetwarzanie wsadowe
vs serwowanie pojedynczych zapytań), w których ten sam algorytm daje bardzo różne
przyspieszenie ([[Badania#Batch a online]]).

**Trening na wszystkich rdzeniach, predykcja w jednym wątku.** `n_jobs=-1` przyspiesza
trening, potem `n_jobs=None` — inaczej `rf.predict` liczyłby równolegle, a nasze metody
sekwencyjnie, i porównanie czasu byłoby nieuczciwe ([[data#train_forest]]).

**Nowe instancje metod dla każdego lasu.** `fit(rf)` wiąże metodę z konkretnym lasem (np.
IB dobiera tablicę do `T` i `l`), więc `build_methods` jest wołane w pętli po seedach. Na
początku przebiegu ([[run#BenchmarkRun]]) jest dodatkowe wywołanie tylko po to, by **błąd w configu wyszedł od
razu**, a nie po godzinie liczenia.

**Pomijanie metody zamiast przerywania.** Gdy dla zbioru brakuje tablicy (np. 5 klas),
[[run#run_forest]] łapie wyjątek z `fit`, wypisuje ostrzeżenie i liczy pozostałe metody. Jedno
wywołanie obejmuje więc zbiory o różnej liczbie klas.

**Benchmark nie liczy metryk.** Do pliku idą tylko dane surowe (predykcje, liczby drzew,
czasy); metryki liczy `analysis2/`. Poprawka albo nowa metryka obejmuje więc stare
przebiegi bez ponownego liczenia ([[Formaty danych#Plik wyników]]).

**Kolumny porównawcze tylko, gdy jest punkt odniesienia.** `*_rf` tylko z `rf_sklearn`,
`*_full` tylko z `full_voting` / `full_averaging`. Brak kolumny jest bezpieczniejszy niż
wartość, która nic nie znaczy.

**Jeden seed na powtórzenie.** Ten sam seed steruje podziałem danych i losowością lasu,
więc przebieg `(dataset, seed, fold)` jest w pełni powtarzalny.

**Podział biblioteka (`quick_inference`) – `benchmark/` – `analysis2/`.** Metody nie wiedzą nic o mierzeniu,
pomiar w `benchmark/` nic o configu (zna go tylko pętla [[run]]), a benchmark nie zna
metryk. Nową metodę dodaje się bez
dotykania benchmarku; benchmarku można używać bez configu, np. w notebooku
([[Architektura]]).

**Konwencja nazw.** Identyfikatory w kodzie i wszystko, co kod wypisuje, są po angielsku;
komentarze, docstringi i dokumentacja po polsku. Klasy w PascalCase, funkcje i zmienne
w snake_case. Wyjątek: klucz `prog` w plikach `.npz`, zostawiony dla zgodności z
istniejącymi tablicami.

## Pakiet quick_inference

**Jeden instalowany pakiet zamiast płaskich modułów w `src/`.** Do 2026-12-02 benchmark
trzeba było uruchamiać z `src/` (`import config`, `from methods import ...`), a skrypty
z `analysis/`, `demo/`, testy i skrypty danych dopisywały `src/` do `sys.path`. Teraz kod
metod jest pakietem `src/quick_inference/` (instalowanym przez `pip install -e .`,
w `requirements-dev.txt`), a skrypty importują go zwykłym `import`.

**Biblioteka zawiera tylko metody.** Pierwsza wersja pakietu (też 2026-12-02) obejmowała
także benchmark, skrypty danych i `paths.py`. Po zwykłej instalacji (`pip install`, nie
`-e`) te części nie działały: [[paths]] szukał `data/` i `config.toml` dwa poziomy nad
pakietem, a tablice IB z `data/tablice/` nie trafiały do pakietu. Teraz:

- `src/quick_inference/` to płaska biblioteka metod (`from quick_inference import Hyper`)
  z tablicami progów jako danymi pakietu (`tables/*.npz`); zależy tylko od numpy, scipy
  i scikit-learn,
- `benchmark/`, `data_generate/` i `analysis2/` są pakietami w katalogu głównym
  repozytorium, uruchamianymi z niego (`python -m benchmark`, `python -m analysis2.binary_analysis`).
  Nie są instalowane; Python znajduje je, bo katalog roboczy jest na ścieżce importu.
  Ścieżki configu są liczone od bieżącego katalogu albo od katalogu głównego, a [[paths]]
  liczy `data/` od położenia `benchmark/`,
- część rejestru zależna od configu (`build_methods`, `rf_sklearn` przez
  `sklearn_soft_voting`, podział metod między lasy) przeszła do [[methods|benchmark/methods]];
  w bibliotece zostały `METHOD_TYPES`, [[registry#build_method]] i [[registry#method_type]].

Katalog skryptów danych nazywa się `data_generate`, nie `datasets`, żeby nie zasłaniał
pakietu `datasets` (HuggingFace).

**Config jako obiekt, nie stałe modułu.** `config.py` czytał plik przy imporcie, a plik
wybierała zmienna `QI_CONFIG`, którą `testing.py` ustawiał z argumentu przed importem.
Testy musiały przeładowywać moduł przez `sys.modules`. [[config#load_config]] zwraca
zamrożony `Config`, więc kilka configów można wczytać w jednym procesie, a argument
wiersza poleceń obsługuje zwykły `argparse` ([[run#main]]).

**Pętla benchmarku jako funkcje.** `testing.py` był sekwencją komórek `# %%` bez funkcji.
[[run]] dzieli ją na [[run#plan_forests]], [[run#iter_splits]] i metody klasy
[[run#BenchmarkRun]]; las i wyniki są zmiennymi lokalnymi [[run#run_forest]], więc pamięć
wraca po każdym lesie bez osobnego `Benchmark.release()`.

**Wyniki nie są stanem obiektu.** `ForestMethods.run` zwraca [[measure#ModeResult]] i niczego
nie zapamiętuje; wcześniej wyniki i opis metod były trzymane w obu klasach i kopiowane.
`forest_methods.py`, `benchmark.py` i `modes.py` były od 2026-12-02 jednym modułem `runner.py`.

**`measure_forest` zamiast klasy `Benchmark` (2026-12-06).** `Benchmark` kopiował wejście,
`run()` wypełniał `results` i `finished_at`, a `to_frame()` składał wiersze; `to_frame()`
przed `run()` dawało pustą ramkę z `finished_at = None`, a domyślne argumenty
(`metadata=None`, `n_online=500`, `test_idx=None`) nie miały żadnego wywołującego. To była
jedna funkcja z ukrytą kolejnością wywołań: [[measure#measure_forest]] zwraca wiersze od razu.
Kolumn przebiegu nie dopisuje: [[storage]] i [[measure]] nie zależą już od siebie
(`BenchmarkSuite.add` dostaje ramkę), a pomiar nie wie, czym jest tożsamość przebiegu.

**Tożsamość przebiegu składana raz (2026-12-06).** Kolumny przebiegu pochodziły z dwóch
miejsc: [[run#run_metadata]] i `measure.run_settings` (`task, T, l, n_test, n_online,
n_repeats`), łączonych w `Benchmark`, a `--resume` składał je drugi raz przed treningiem,
zakładając, że `l = len(np.unique(y_train))` i `T = n_trees` zgadzają się z tym, co
`ForestMethods` odczyta z lasu. Teraz `run_metadata` składa całość przed treningiem, te same
metadane służą wznawianiu i zapisowi, a [[run#run_forest]] sprawdza `T` i `l` z wytrenowanym
lasem (`RuntimeError` zamiast cichego rozjazdu `--resume`).

**Jeden właściciel podziału metod między lasy (2026-12-06).** [[run#plan_forests]] decydował
o lasach, osobna flaga `split_methods` (ten sam warunek zapisany drugi raz) o filtrowaniu,
`iter_splits` budował zbiór walidacyjny niezależnie od planu, a `methods_for_forest`
sprawdzał `train_set` jeszcze raz. Teraz `plan_forests` zwraca {las: nazwy metod}, a reszta
tylko z tego czyta.

**Bez reeksportów w `benchmark/__init__.py` (2026-12-06).** Pakiet reeksportował ~40 nazw ze
wszystkich modułów, więc nawet `from benchmark.paths import ...` ([[generate]], `analysis2/`)
ładował sklearn, pyarrow, bibliotekę i warstwę pomiaru, a każda nazwa miała dwie ścieżki
importu, używane na zmianę. Importy idą teraz z modułu (`from benchmark.storage import
iter_runs`).

**Moduły benchmarku nazwane według roli (2026-12-03).** `run.py` (klasa `Runner`),
`runner.py` i `suite.py` miały prawie te same nazwy i nie mówiły, co robią. Teraz [[run]]
(klasa `BenchmarkRun`) to pętla, [[measure]] pomiar (`ForestMethods`, od 2026-12-06
`measure_forest` zamiast klasy `Benchmark`),
a [[storage]] wszystko o pliku wyników, także `BenchmarkSuite`. Scenariusze są w małym
module [[modes]], żeby [[config]] nie importował warstwy pomiaru. Dane lasu i podziału
chodzą jako `TrainData` / `Split` ([[run#TrainData / Split]]) zamiast krotek rozpakowywanych
po pozycji.

**Moduły biblioteki według roli (2026-12-06).** `base.py` łączył aliasy typów, walidację
parametrów, `FastTree`, `forest_memo` i klasy bazowe, a `regression.py` bazę regresji, metody
odniesienia, mnożniki, pętlę i `GleeRegression`, choć docstring pakietu obiecuje „każda
metoda w osobnym module”. Teraz: [[types]] (aliasy, bez importów z pakietu, więc nie ma
cykli), [[params]] (walidacja, przyrostki nazw), [[trees]], [[memo]], [[base]] (klasy
bazowe obu zadań), [[reference]] (wszystkie metody odniesienia; dawne `voting.py`),
[[regression]] (pętla i mnożniki) i [[glee_regression]]. Importy z najwyższego poziomu
(`from quick_inference import Hyper`) się nie zmieniły; głębokie importy idą z modułu, który
definiuje nazwę, bez reeksportów (jak w `benchmark/`).

### Wersja formatu pliku wyników

Plik wyników ma w metadanych Parquet numer formatu (`qi_format`, [[storage#Wersja formatu]]),
a benchmark **odmawia** dopisania do pliku innego formatu. Wcześniej tylko ostrzegał
(`UserWarning`), a nowe wiersze lądowały obok starych: zastępowanie porównuje kolumny
przebiegu, a w starszym pliku ich brakuje (np. `fold`), więc stary i nowy wiersz tego samego
przebiegu liczyły się jako dwa przebiegi, a `--resume` liczył wszystko od nowa. Ostrzeżenie
łatwo przeoczyć w długim logu, a skutek (podwójne wiersze, inne średnie) wychodzi dopiero
w analizie. Błąd na starcie ([[storage#recover]]) kosztuje tylko zmianę `out_file`.
Analiza czyta każdy format ([[storage#read_results]]), więc stare pliki dalej się przydają.

Format 2 (2026-12-03) to porządki przed przebiegami `*_main`, gdy nie było jeszcze żadnych
wyników końcowych: stała kolejność kolumn w grupach (tożsamość → metoda → czas → tablice →
pochodzenie), nazwy `train_set` (zamiast `forest_data`) i `finished_at` (zamiast `date`,
który był chwilą utworzenia `Benchmark`, czyli **przed** pomiarem), bez kolumny `n_trees`
(zawsze równej `T`; liczba drzew z configu to `T`, bo trening jej nie zmienia).

**Bez parametru katalogu tablic w `IBPruning`.** Katalog tablic (`TABLE_DIR`,
`src/quick_inference/tables/`) jest stałą modułu [[ib_pruning]]; `generate_table` ma
argument `out_dir`, bo to funkcja, nie metoda. Nowy argument konstruktora trafiłby do kolumny
`params` pliku wyników i zmienił zapisane wiersze, a tożsamość metod musi zostać ta sama
dla starych przebiegów.

Wyniki przed i po zmianie są identyczne (poza czasami, datą i wersją kodu) dla
`configs/{binary,multiclass,regression}_config_simple.toml` (dziś `configs/check/`).

### Bagging modeli liniowych i MLP: tylko hard voting

Część biblioteczna; strona benchmarku (model jako wariant lasu, puste kolumny dla lasu
losowego, `bag_max_features = 0.7`) jest w [[#Cele: zgodność i czas]], akapit „Zespoły inne
niż las”.

**Członkowie baggingu jako `FastNet` (2026-12-17).** Reguły stopu korzystają tylko
z `member.predict` (indeks klasy) i indeksów bootstrapu, więc działają na każdym zespole
wymienialnych członków. `BaggingClassifier` z `LogisticRegression`, `LinearSVC` albo
`MLPClassifier` dostaje opakowanie [[trees#FastNet]] przez to samo `fast_trees`, a metody
się nie zmieniają. Model liniowy to sieć bez warstw ukrytych, więc jedna klasa obsługuje
wszystkie trzy.

- **Tylko hard voting.** Soft voting na drzewach czyta rozkłady klas liści (GLEE soft,
  SOFTMAX soft z urnami liści OOB, `rf_sklearn`). Dla modelu liniowego odpowiednikiem byłby
  `predict_proba`, ale SOFTMAX soft kalibruje się na tablicy liści, a `SVC(probability=True)`
  daje rozkład z argmax niezgodnym z `predict`. Te warianty rzucają `ValueError` w `fit`
  (`_require_trees`), a benchmark je pomija.
- **Skaler w wagach.** Modele liniowe i MLP potrzebują standaryzacji, ale biblioteka dostaje
  surowe `X`. Członek to `Pipeline(StandardScaler, model)`, a `FastNet` wlicza skaler
  w pierwszą warstwę, więc predykcja to jedno mnożenie macierzy na warstwę.
- **Różnorodność.** Na danych syntetycznych (51 członków) jednomyślnych jest ok. 3% próbek
  w lesie losowym, 40–50% w baggingu LR / MLP przy `max_features = 0.7` i ok. 95% przy
  `max_features = 1.0`; stąd `bag_max_features` w configu benchmarku.
- **Odniesienie testów.** `predict` członka na jego kolumnach, na wejściu zaokrąglonym do
  `float32` (biblioteka dostaje `float32` z `_X32`), a nie `BaggingClassifier.predict`, który
  dla członków z `predict_proba` jest soft votingiem.

## Protokół badań: zbiory, podziały, testy

Decyzje z przeglądu wyników `binary_full.parquet` (10 zbiorów × 10 seedów × 20 metod),
który pokazał, że dane nie pozwalały na mocne wnioski: Wilcoxon dla 171 par dał 98
surowych p < 0,05 i 0 po Holmie, a najmniejsze możliwe p przy 10 zbiorach (2/2¹⁰ = 0,002)
jest większe od progu Holma dla 171 par (< 0,0003).

**2 × 5 stratyfikowana walidacja krzyżowa zamiast 10 losowych podziałów 70/30.** Przy
losowych podziałach próbka trafiała średnio do 3 z 10 zbiorów testowych, a raport sumował
`b`, `c` McNemara po seedach, czyli liczył te same próbki kilka razy (p zaniżone), a TOST
z parami = seedy zaniżał wariancję. W walidacji krzyżowej każda próbka jest w teście
dokładnie raz na seed, więc testy na poziomie próbek liczy się na **przejściu** (wszystkie
foldy seeda), a liczba lasów na zbiór zostaje ta sama (10), każdy na 80% danych
([[Konfiguracja#Podział danych: seeds i folds]]). Stratyfikacja zawsze w klasyfikacji
(też w podziale train/test i przy zbiorze walidacyjnym): stała liczba przykładów klas
rzadkich w foldach (`rare_event` ma 0,5% klasy rzadkiej).

**Indeksy próbek w pliku wyników (`test_idx`).** Bez nich nie da się sparować predykcji
tej samej próbki między przebiegami ani sprawdzić, że foldy pokrywają zbiór. Kolumna jest
opcjonalna i poza tożsamością przebiegu (jak `y_proba`), więc stare pliki dalej się
wczytują, a `--resume` działa bez zmian. Indeksy są permutowane, bo `KFold` zwraca je
posortowane, a scenariusz online bierze pierwsze `n_online` próbek.

**Więcej zbiorów zamiast więcej seedów.** Moc testów między metodami zależy od liczby
zbiorów, nie wierszy ani seedów. Dlatego ok. 10 zbiorów rzeczywistych na zadanie z UCI
(wyłącznie licencja CC BY 4.0, sprawdzona na stronie każdego zbioru), co daje razem
z syntetycznymi 16–19 zbiorów na zadanie ([[Zbiory danych]]). Limit 100 000 wierszy
(fold testowy ok. 20 000 próbek wystarcza do testów w obrębie zbioru), klasy < 100 wierszy
usunięte (co najmniej 20 próbek klasy w każdym foldzie testowym), klasy zakodowane jako
`0..l−1`.

**Osobne ziarno dla każdego zbioru syntetycznego.** Wszystkie miały `random_state = seed`
z configu, więc `noisy_labels` i `outliers` dzieliły 19 600 z 20 000 wierszy i nie były
niezależnymi zbiorami. Ziarno to teraz funkcja `seed` i nazwy zbioru; dodanie zbioru nie
zmienia pozostałych. Małe i kontrolne zbiory (`*_small`, `*_check`) są w
`generated/sanity` i nie wchodzą do testów (`binary_small`: 300 próbek testowych,
mediana `b + c` McNemara = 3).

**Główne testy względem kontroli.** Pytanie badawcze brzmi „czy metoda daje to samo co
pełny las”, a nie ranking wszystkich par, więc testem głównym jest Wilcoxon każdej metody
z `full_voting` / `full_averaging` z Holmem po k − 1 porównaniach, a post-hoc po
Friedmanie to porównanie rang z kontrolą (Demšar 2006). Pary wszystkich metod i Nemenyi
zostają jako dodatkowe; Nemenyi i post-hoc odrzucają H0 tylko po odrzuceniu jej przez
Friedmana (decyzja z F Imana–Davenporta). Raport ostrzega, gdy przy N zbiorach Wilcoxon
nie może odrzucić H0 (2/2ᴺ >= α/(k − 1)). `agree_full` kontroli to zawsze 1, więc dla tej
metryki test z kontrolą nie ma sensu; zamiast niego w testach z kontrolą jest jakość
(`balanced_accuracy` / `r2`) i przyspieszenie (usunięty pakiet `analysis/`; `analysis2` testuje względem metody własnej, [[common]]).

**Jedna metoda z rodziny w głównym porównaniu.** 8 porównań z kontrolą zamiast 171 par:
przy N = 16–19 zbiorach Wilcoxon może odrzucić H0 (2/2¹⁶ ≪ 0,05/8). Warianty (kolejność
drzew, kalibracja walidacyjna, opcje własne, inne `pi`) są w configach ablacyjnych, na tych
samych podziałach i lasach.

**TOST z poprawką Nadeau–Bengio.** Różnice z przebiegów, których zbiory uczące się
nakładają, nie są niezależne; wariancja średniej to s²(1/J + n_test/n_train) zamiast s²/J
(przy 2 × 5: czynnik 0,35 zamiast 0,1). Między zbiorami (pary = zbiory) poprawki nie ma.

**Poza zakresem.** TOST dla regresji (brak uzgodnionego marginesu dla R² / MAE), zbiory
z OpenML, grupowa walidacja krzyżowa (po pacjencie w `ct_slices`, po czasie w
`eeg_eye_state`): wyciek między foldami wpływa na jakość lasu, ale nie na zgodność metody
z pełnym lasem, którą badamy.

## Cele: zgodność i czas

**Dwa cele, osobne configi** (2026-12-03). `configs/` miał 12 plików (`main`, `ablation`,
`params`, `simple` × 3 zadania), wszystkie z pomiarem czasu (`n_repeats` 3–4, `batch`
i `online`), także tam, gdzie pytaniem była zgodność: `ablation` i `params` (37–77 metod)
płaciły 3–4× za czasy, których nikt nie czytał. Zgodność i liczba drzew nie zależą od
powtórzeń ani od obciążenia komputera, czas — tak. Dlatego `configs/agreement/` liczy
wszystkie warianty metod raz (`n_repeats = 1`, tylko `batch`; trzy zadania mogą liczyć się
równolegle), a `configs/time/` (na razie pusty) dostanie pomiar czasu z jego zasadami (jedna
sesja, powtórzenia, `online`). Szybkie sprawdzenia przeszły do `configs/check/`.

**Siatka metod: jeden czynnik naraz.** Pełny iloczyn opcji (`pi` × kolejność × kalibracja ×
`multiclass` × opcje rodziny) to setki metod na zadanie. Siatka: wariant domyślny każdej
rodziny dla `pi` 0,95 i 0,98 (dwa punkty krzywej koszt – zgodność i test gwarancji przy
dwóch `pi`; od 2026-12-03 tylko te dwa poziomy, z wyboru, bez 0,99 i 0,995) i każda
niedomyślna wartość każdej opcji osobno przy `pi = 0.98`. Dotyczy to też `pi_glee` (wariant
`_pg95`). MARGIN zamiast `pi` ma `k` −1 / 0 / 1 / 2. Obejmuje wszystko z dawnych `main`, `ablation` i `params`. Opcje,
których nie ma w domyślnej nazwie metody (`n_prior`, `smooth`, `min_votes`, `fpc`,
`one_sided`, `n_calib`, `pi_glee`, `t_min`), dostają `name` z przyrostkiem (`_np1000`,
`_sm0`, `_mv5`, `_nofpc`, `_2s`, `_nc1000`, `_pg95`, `_tmin10`). Wychodzi 65 / 73 bloków
(binarne / wieloklasowe) + `rf_sklearn`.

**Wieloklasowa: wybrany zestaw pięciu metod (2026-12-17).** Zamiast siatki „jeden czynnik naraz”
(79 bloków) 25 bloków: IB, HYPER, OWN, GLEE i MARGIN (z MARGIN_WC `rule = "normal"`), bez SOFTMAX
i MARGIN_PI. Dla metod z `pi` poziomy 0,95 i 0,98; IB z `multiclass` 2 / 3 / 4, OWN z `lam`
0,25 / 0,5 / 0,75, MARGIN i MARGIN_WC z `k` −1 / 0 / 1 / 2. Bez `"full"`, bo przy 4+ (IB: 5+)
klasach metoda jest pomijana i wypada z testów między zbiorami. Kolejność wszędzie `fixed` (także
GLEE), kalibracja tylko out-of-bag, więc jeden las na przebieg (`val_size = 0`). Cel czasu mierzy
te same metody na tych samych zbiorach. HYPER i OWN tylko z `multiclass = 2`: przy `k = 3`
i 501 drzewach `fit` liczy osobną tablicę dla każdej klasy, ok. 12 s na klasę i wariant (`letter`,
26 klas: 329 s, a `k = 2` 2,7 s), czyli ok. 95 h samego uczenia przy ośmiu wariantach i 25 lasach
na zbiór. W próbie na trzech zbiorach (po jednym lesie, `pi = 0.98`) HYPER z `k = 3` pytał prawie
tyle samo drzew co z `k = 2` (165 i 179, 20 i 21, 5 i 5). To za mało na wniosek, że `k = 3` nic nie daje.

**Regresja: mała pełna siatka (2026-12-17).** Zamiast jednego czynnika naraz: `pi` 0,95 / 0,98 ×
`delta_std` 0,05 / 0,1, a dla `own_reg` także × `t_oob` 5 / 20 / 50, czyli 4 warianty `glee_reg`
i 12 `own_reg`; kalibracja, kolejność drzew, `fpc`, `t_min` i rozmiary próbek zostają domyślne.
Cel czasu mierzy te same 16 wariantów na tych samych zbiorach, więc każda metoda z tabel
zgodności ma też czas. `delta_std` 0,01 odpada: w pliku testowym (201 drzew bez limitu
głębokości) `glee_reg` oszczędzał przy niej tylko 12% drzew. Las jak w klasyfikacji binarnej:
501 drzew, głębokość 5.

**Pięć seedów.** Wahanie `agree_full` między lasami (odchylenie standardowe po 10 seedach,
`binary_full` / `regression_full`, 3 seedy `multiclass_params`; mediana / 90. percentyl po
zbiorach): binarne 0,0015 / 0,006, wieloklasowe 0,002 / 0,0075, regresja 0,0067 / 0,014. To
więcej niż błąd dwumianowy zbioru testowego (~0,001), więc o precyzji decydują seedy, nie
liczba próbek. Różnice dwóch metod na tym samym lesie nie wahają się mniej (binarne 0,0019,
regresja 0,0049). Cel: średnia zgodność zbioru z dokładnością ±0,25 pp przy 95%, żeby
naruszenie gwarancji `agree_full >= pi` o 0,5 pp było widoczne (cel ustalony przy siatce
z `pi` do 0,995, gdzie to połowa odstępu 0,99–0,995), czyli k = (1,96·σ / 0,0025)² / 5 seedów przy 5 foldach:
binarne 4,4 (90. percentyl), wieloklasowe 6,9 (90. percentyl), regresja 5,5 (mediana; dla
90. percentyla 24, poza zasięgiem). Wybrane k = 5 dla wszystkich zadań.

**Odczyt i scalanie strumieniowe.** Przy ~75 metodach (z lasem bez zbioru walidacyjnego)
i ~1,5 mln wierszy testowych na seed (z wariantami lasu) plik binarny ma ~120 mln predykcji
na seed; w pandas to ~28 B na predykcję, czyli ~3,3 GB na seed, ~17 GB przy pięciu seedach,
a dawne scalanie (`pd.concat` pliku i części) chwilowo podwajało
to przy 31 GB RAM. Dlatego `store_runs` czyta z pliku i części tylko kolumny tożsamości,
a wiersze przepisuje przebieg po przebiegu (`ParquetWriter`, przebieg = grupa wierszy),
a analiza (dziś `analysis2`, [[common]]) czyta plik przebieg po przebiegu
([[storage#iter_runs]]). Pomiar: scalenie do pliku 30 i 60 przebiegów po 80 metod × 40 000
próbek — szczyt pamięci 0,74 i 0,81 GB (pełny odczyt pierwszego: 5,6 GB). Wyniki raportu
i podsumowania są identyczne jak przy pełnym odczycie, z jednym wyjątkiem przy `--target`:
klasa pozytywna zbioru binarnego (najrzadsza) jest liczona z całych zbiorów testowych, a nie
z części ewaluacyjnych po kalibracji; różni się tylko w zbiorach prawie zrównoważonych, gdzie
wybór najrzadszej klasy jest przypadkowy.

**Warianty lasu (`class_weight`).** Wagi klas są parametrem lasu, nie metody: zmieniają las,
na którym działają wszystkie metody i odniesienie. Żeby porównać ten sam zbiór z wagami i bez,
lista wartości w `[forest.per_dataset.<zbiór>]` trenuje osobny las dla każdej na tym samym
podziale i z tym samym seedem (porównanie w parach). `class_weight` jest kolumną przebiegu
(inaczej las z wagami zastąpiłby wiersze lasu bez wag), a brak wag zapisuje się jako pusta
wartość, jak w plikach sprzed tej kolumny, więc `--resume` dalej je rozpoznaje. Testy między
zbiorami liczą tylko las bez wag: wariant tego samego zbioru nie jest niezależną jednostką.
`agree_full` porównuje metodę z pełnym głosowaniem jej własnego lasu, więc różnica wariantów
mówi, czy wczesne zatrzymanie zachowuje się inaczej na lesie z wagami (więcej drzew, inna
zgodność na klasie rzadkiej), a jakość względem `y_true` porównuje się wprost.

**Zespoły inne niż las (`model`, `bag_max_features`).** Metody wczesnego zatrzymania
potrzebują tylko głosów członków, więc działają też na baggingu modeli liniowych i małych
sieci (sklearn `BaggingClassifier`). Model jest parametrem lasu, nie metody, i dlatego jest
wariantem lasu jak `class_weight`: lista modeli trenuje kilka zespołów na tym samym
podziale, a kolumny `model` i `bag_max_features` są w tożsamości przebiegu, puste dla lasu
losowego (jak brakujące kolumny w starszych plikach, więc bez podbijania formatu i z
działającym `--resume`). Nazwy modeli są napisami (`bagging_mlp16x8`), a nie tabelą
parametrów, bo wariant musi dać się zapisać w jednej kolumnie i w liście TOML. Każdy członek
to `StandardScaler` + model: modele liniowe i sieci zależą od skali cech, a skaler uczony
w członku nie widzi danych testowych. `bag_max_features = 0.7` domyślnie, bo przy wszystkich
cechach członkowie baggingu regresji logistycznej zgadzają się na ~95% próbek, więc niemal
każda metoda zatrzymałaby się po kilku głosach i benchmark nie rozróżniłby metod. Tylko
głosowanie twarde: członek nie ma liści z rozkładami klas, więc warianty `voting = "soft"`
i `rf_sklearn` (średnia `predict_proba`) nie mają tu odpowiednika. `max_depth` dotyczy
drzew, więc przy baggingu jest błędem configu, a nie cichym pominięciem. `class_weight`
(od 2026-12-17) przechodzi do modelu bazowego, tylko `"balanced"` i tylko dla modeli
liniowych, z tego samego powodu co w lesie: porównanie w parach pokazuje, jak wczesne
zatrzymanie zachowuje się, gdy granica decyzji przesuwa się ku klasie rzadkiej. W próbnym
przebiegu (51 członków, `imbalanced`) wagi podniosły balanced accuracy LR z ~60 do ~74%, ale
obniżyły macro-F1 i accuracy, a HYPER potrzebował 7% członków zamiast 2%; las z wagami
(`multi_imbalanced`) podniósł też macro-F1. Członek liczy wagi ze swojej próbki bootstrapowej, więc `"balanced"` jest
odpowiednikiem `"balanced_subsample"` lasu i drugiej nazwy na to samo nie ma (dwie nazwy
dałyby dwie tożsamości przebiegu dla jednego zespołu). Sieci nie dostają wag:
`MLPClassifier` ich nie ma, a ważenie przez `sample_weight` albo nadpróbkowanie wymagałoby
własnego modelu bazowego; kombinacja z wagami jest błędem configu, a nie cichym
pominięciem. Opakowanie członków i blokada soft votingu w bibliotece:
[[#Bagging modeli liniowych i MLP: tylko hard voting]].

**Bagging w celu zgodności (2026-12-17).** `configs/agreement/{binary,multiclass}/bagging.toml`
(LR, LinearSVC) i `mlp.toml` (MLP16) liczą bagging osobnymi configami, ale do tego samego
`out_file` co `all.toml`. MLP ma własny plik, bo jego trening trwa o rzędy wielkości dłużej:
modele liniowe można policzyć szybko, a sieci osobno. Osobny config, bo `[forest]` jest iloczynem kartezjańskim kluczy, a las losowy
ma `max_depth = 5`, którego bagging nie przyjmuje (lista `max_depth` dałaby też las bez limitu
głębokości). Ten sam plik, bo przebieg odtwarza się z seeda: zbiór testowy jest ten sam,
a `analysis2` widzi bagging jako kolejne komórki obok lasu z wagami klas, bez zmian w kodzie
analizy; testy między zbiorami i tak biorą tylko las domyślny. 501 członków, bo tablice IB są
dla T = 501. `val_size = 0` i tylko warianty out-of-bag: drugi zespół (`train_no_val`)
podwoiłby czas, który i tak w całości zjada trening sieci (zespół 501 sieci MLP16 uczy się
ok. 1–1,5 min na 16 rdzeniach na zbiorach phishing i magic, czyli rząd doby na zadanie;
bez `early_stopping` było to ok. 6 min, patrz niżej). Metody to warianty z
`analysis2` i podstawowe warianty pozostałych rodzin (23 bloki), a nie cała siatka z `all.toml`:
pytaniem jest, czy ranking metod przenosi się na inne zespoły, a nie wpływ każdej opcji.
Bez `class_weight` per zbiór, bo `MLPClassifier` nie ma wag klas (porównanie wag dla modeli
liniowych: `configs/check/bagging.toml`).

**Wieloklasowy bagging bez LinearSVC na sensorless_drive i covertype (2026-12-18).** Trening
zespołu, a nie metody, zajmuje prawie cały czas przebiegu baggingu. Na tych dwóch zbiorach
jeden członek `LinearSVC` (postać prymalna, zbieżny w 5–8 iteracjach, bez ostrzeżeń) uczy się
108 s i 47 s, na pozostałych 1–5 s. To ok. 18 h i 8 h na 25 przebiegów. Dlatego
`[forest.per_dataset]` w `configs/agreement/multiclass/bagging.toml` zostawia tam tylko
`bagging_lr` i te dwie komórki są puste. Zmiana `tol` albo `dual` członka zmieniłaby znaczenie
`bagging_linsvc` między zbiorami, a podpróbkowanie danych zmieniłoby zbiór uczący wobec lasu.

**MLP z `early_stopping` (2026-12-17).** Członek MLP16 domyślnego `MLPClassifier` (adam,
`tol = 1e-4` na stracie uczącej) robił 100–400 epok, a zespół 501 sieci uczył się ok. 6 min
(phishing 355 s, magic 321 s, 16 rdzeni), co dawało kilka dni na config zgodności.
`early_stopping=True` (stop, gdy wynik na 10% próbki członka nie rośnie przez 10 epok) kończy
po 30–50 epokach: zespół 65 s / 77 s. Pomiar pojedynczego członka (jeden wątek): `tol = 1e-3`
daje podobny zysk; `lbfgs` (`max_iter = 200`) jest 2–5x szybszy i najdokładniejszy, ale liczy
gradient na całej próbce, więc na dużych zbiorach zysk maleje, i nie łączy się z
`early_stopping` (sklearn stosuje je tylko dla `adam` / `sgd`); `max_iter = 100` i większy
`batch_size` dają tylko 1,2–2,5x; ograniczenie wątków BLAS w powtórzonym pomiarze nic nie
dało. Koszt: zespół ze wczesnym zatrzymaniem jest mniej dokładny (phishing 96,8 → 94,3%,
magic 87,7 → 86,9%), a zgodność metod z pełnym zespołem i liczba odpytanych członków prawie się
nie zmieniają (HYPER_pi98: 5,2 → 6,1 i 11,1 → 9,4 członka). Badanie dotyczy wczesnego
zatrzymania na danym zespole, nie najlepszej sieci, więc szybszy trening jest wart tej straty.
Zmiana bez nowej nazwy modelu, bo przed nią nie było wyników `bagging_mlp*` poza
`configs/check/bagging.toml`.

**Wieloklasowy MLP: 2 seedy, bez multi_large, `batch_size = 512` (2026-12-19).** Na zbiorach
wieloklasowych członkowie MLP16 z `early_stopping` robią 50–160 epok, a nie 30–50 jak na
phishing i magic. Pomiar (64 członki, seed 1 / fold 0, przeskalowany do 501, 16 rdzeni): zespół
uczy się od 0,6 min (multi_imbalanced) do 43 min (multi_large, 400 tys. wierszy uczących)
i 15 min (multi_rare_class). Cały `configs/agreement/multiclass/mlp.toml` (17 zbiorów x 25
przebiegów) to ok. 45 h samego treningu, z czego multi_large ok. 18 h. Dlatego config bierze
seedy 1–2 (10 zespołów na zbiór; podziały te same co w `all.toml`, więc predykcje parują się
z lasem) i pomija multi_large (pusta komórka, jak `bagging_linsvc` na dwóch zbiorach wyżej).
Pytaniem jest przeniesienie rankingu metod na inny zespół, a do tego wystarcza 10 zespołów na
zbiór; traci się porównanie rozrzutu między seedami z lasem. Członek MLP ma też `batch_size =
512` zamiast domyślnych 200 (przy sieci 16 neuronów krok adama to głównie narzut Pythona):
epok jest o 15–30% więcej, ale epoka jest tańsza, więc zespół uczy się 1,1–1,5x (średnio
1,24x) szybciej. Razem: 160 zespołów, ok. 8,3 h treningu. Podpróbkowanie danych członka
(`max_samples`) odrzucone z tego samego powodu co przy LinearSVC; mniej członków nie, bo
tablice IB są dla T = 501. `batch_size` dotyczy każdego `bagging_mlp*` (także binarnego),
bez nowej nazwy modelu, bo pełnych wyników MLP jeszcze nie było.

## Metody

### softmax: temperatura kalibrowana na urnach z głosów OOB

(2026-12-17) SOFTMAX stopuje, gdy `softmax(beta · głosy)` daje liderowi `≥ pi`
([[Metoda SOFTMAX]]).

- **Kalibracja `beta`, a nie stały softmax.** `beta = 1` to posterior przy założeniu, że
  każde drzewo ma rację z `q ≈ 0,73` dla każdej próbki; na próbkach bez konsensusu stała
  przewaga pada przypadkiem (sprawdzenie na 51 drzewach: `agree_full` do 0,887 przy
  `pi = 0,95`). Wariant `beta = 1.0` zostaje w configach jako ablacja.
- **Jedna `beta` zamiast temperatury dla każdej próbki.** Temperatura dla próbki wymaga
  a priori na `q` i rozkładu reszty lasu, czyli prowadzi do IB / HYPER; SOFTMAX ma być ich
  najprostszym punktem odniesienia. Z tego samego powodu bez EM: cel (decyzja pełnego
  lasu) jest obserwowany na danych kalibracyjnych, więc nie ma zmiennej ukrytej.
- **Urny z głosów OOB zamiast uciętych trajektorii.** Na próbkę uczącą głosuje ok. 37%
  lasu, a próbka, która nie stanie w tym czasie, liczyłaby się jako zgodna: kalibracja
  zawyżała zgodność (3 klasy, 51 drzew: 0,922 na teście przy `pi = 0,95`). Głosy OOB
  przeskalowane do `T` (jak a priori HYPER) i losowane bez zwracania dają `beta` bliską
  kalibracji na zbiorze walidacyjnym. Kolejność drzew przy `calib = "oob"` nie gra więc roli
  w kalibracji, tylko w predykcji.
- **Największa `beta` z warunkiem dla wszystkich mniejszych**, tuż pod pierwszym złym
  progiem (względnie `1e-9`): krzywa zgodności nie musi być monotoniczna (jak w MARGINPI),
  a odstęp chroni przed zaokrągleniami na progu. Ta sama decyzja na kalibracji co każda
  `beta` z przedziału pod złym progiem, więc wybór największej daje najwcześniejszy stop.
- **Tablica `exp(−beta d)` zamiast `exp` w predykcji.** Przewagi lidera są całkowite
  z `0..T`, więc reguła to suma odczytów z tablicy; online krok stopu jest ok. 3× tańszy
  (mierzone: 4,9 → 1,7 µs), a czas online porównuje się z IB.
- **Krzywa kalibracji strumieniowo i raz na las.** Z milionów rekordów (stanów, w których
  próbka mogłaby stanąć) zmienia zgodność ok. 0,1%; pętla zapisuje tylko te zmiany (pamięć
  ok. 600 MB → 11 MB przy 20000 próbkach i 501 drzewach). Krzywa zależy tylko od
  trajektorii, `l` i `pi`, więc warianty `_cp` i `_rand` (przy OOB) dzielą ją przez
  `forest_memo`.
- **`pi ∈ (0,5; 1)`.** Przy `pi ≤ 0,5` remis lidera mógłby stopować, a `pi = 1` nigdy nie
  jest osiągalne.

### softmax: soft voting kalibrowany pod `rf.predict`, urny z liści OOB

(2026-12-17) `voting = "soft"` stosuje tę samą regułę do sum prawdopodobieństw klas z liści.

- **Cel kalibracji to soft voting całego lasu** (`rf.predict`), a nie `full_voting`.
  Stop na głosach miękkich z kalibracją pod twarde głosowanie mieszałby dwie definicje
  wyniku. Tak samo działa `GLEE_soft`. W `agree_full` (względem `full_voting`) wariant
  wypada więc gorzej. Właściwe porównanie to zgodność z `rf_sklearn`.
- **Urny z liści OOB, nie z przeskalowanych głosów.** Wektorów nie da się przeskalować do
  `T` jak liczby głosów. Urna powtarza rozkład liścia każdego drzewa OOB `⌊T/m⌋` albo
  `⌈T/m⌉` razy (największe reszty przy równych wagach). Trajektorie trzymają identyfikatory
  liści (`int32`, `T × n`) i małą tabelę osiągniętych liści, a nie tablicę `T × n × l`
  liczb zmiennoprzecinkowych (40 MB zamiast ok. 240 MB przy 3 klasach i 20000 próbkach).
- **Jedna `change_points` dla obu wariantów** (`table=None` to dotychczasowa ścieżka,
  bitowo bez zmian). `min_beta` i krzywa nie zależą od tego, czy przewagi są całkowite.
- **Bez tablicy w predykcji soft.** Przewagi są rzeczywiste, a `l` wywołań `exp` na krok
  to mało wobec przejścia drzewa. Analiza, gdzie tablica ma sens: [[Metoda SOFTMAX]].
- **Poprawka rozrzutu urny `c = √(m (T − 1) / ((m − 1) T))`.** Bez niej kalibracja OOB
  była optymistyczna (7 z 12 przebiegów małego sprawdzenia poniżej `pi`). Diagnoza
  (30 przebiegów, [[Metoda SOFTMAX]]) rozdzieliła dwa źródła. Główne to zmienność:
  nawet wyrocznia skalibrowana na samym zbiorze testowym daje pod `pi` połowę przebiegów,
  bo przy stałej kolejności wszystkie próbki dzielą te same pierwsze drzewa, a cel
  punktowy leży na `pi`. Drugie to obciążenie urny: `beta` z urny z 37% drzew próbki
  testowej wychodziła o ok. 2% za duża, a z urny OOB tyle samo, więc różnica OOB / test
  nie gra roli. Przyczyną jest zaniżona wariancja populacji `m` wektorów. Pełna poprawka
  `√(m/(m − 1))` przesadzała, a dokładny czynnik z `(T − 1)/T` sprowadza `beta` do
  poziomu wyroczni. Liczy się go w locie z sum (`c S_k + k (1 − c) S̄`), bez tabeli
  wektorów dla każdej próbki (ok. 90 MB przy 3 klasach, 20000 próbkach i 501 drzewach).
  Urna wersji hard zostaje bez poprawki: głosy są całkowite, a całkowite progi przewagi
  dają zapas.
- **Zmienności nie usuwa żadna poprawka urny.** Cel punktowy obiecuje zgodność `pi`
  średnio, a nie w każdym przebiegu. Zapas daje `bound = "cp"` (częściowo, bo bierze pod
  uwagę tylko losowość zbioru kalibracyjnego) albo `calib = "val"`.

### own_reg: GLEE z wartością startową z OOB zamiast a priori odwrotnego chi-kwadrat

(2026-12-14) `own_reg` był regresyjnym IB z a priori wariancji wyjść: σ²ₓ każdej próbki
miało skalowany rozkład odwrotny chi-kwadrat (`nu0`, `sigma0_2`), oba parametry z
empirycznego Bayesa na wariancjach OOB (`fit_variance_prior`), mnożnik t-Studenta
o `nu0 + t − 1` stopniach swobody. Teraz to `glee_reg`, w którym liczenie rozrzutu zaczyna
się w treningu: `sigmaoob_2` = mediana wariancji wyjść drzew OOB próbek uczących, a próbka
testowa startuje z sumą kwadratów `t_oob · sigmaoob_2` i `t_oob` stopniami swobody;
`t_oob` jest stałą z configu (domyślnie 5), mnożnik normalny z poprawką na populację
skończoną.

- **Prostsza metoda, ten sam wzór w inferencji.** Wzór na `sigma_t²` się nie zmienia; znika
  tylko model, z którego brało się `nu0` (dopasowanie rozkładu F metodą największej
  wiarygodności). Na `generated/regression` wersja z empirycznym Bayesem dawała praktycznie
  to samo co stałe `nu0 = 5` (zgodność 0,978 wobec 0,980, tyle samo drzew,
  [[regression#Przed poprawką]]), stąd domyślne `t_oob = 5`.
- **Mnożnik GLEE.** Metoda ma być `glee_reg` z innym liczeniem rozrzutu; po kalibracji
  `pi_adj` kwantyl t-Studenta i normalny różnią się o kilka procent ([[#Metody wycofane]],
  `ib_reg`), a `t_oob = 0` daje dokładnie `glee_reg` z tym samym `t_min`.
- **`t_min = 15` domyślnie** (jak `min_votes` GLEE przy `pi ≤ 0,99`, stałe dla każdego
  `pi`). Wartość startowa sama stabilizuje rozrzut, więc wcześniej było 2; 15 trzyma
  `own_reg` przy tej samej ochronie przed przypadkowym stopem po kilku drzewach co
  `glee_reg`, a wariant `_tmin2` w agreement configu pokazuje, ile kosztuje.
- **Mediana, nie wariancja połączona** (`Σ S_i / Σ d_i`): średnią podnoszą próbki, na
  których drzewa bardzo się nie zgadzają.
- **`t_oob` i `n_prior` to różne rzeczy.** `t_oob` to waga wartości startowej w wyjściach
  drzew (jedna próbka ucząca ma ok. `T/e` wyjść OOB, więc „waga jednej próbki” byłaby
  rzędu 184 przy `T = 501`, czyli prawie stałe `sigma`); `n_prior` wpływa tylko na
  dokładność mediany.
- Nazwy w kodzie: `t_oob`, `sigmaoob_2` (dawniej `nu0`, `sigma0_2`), także w
  `SequentialRegression` i `sum_sq_threshold`. Stare wyniki `OWNREG_nu*` zostają w plikach
  pod starymi nazwami; agreement config regresji trzeba uruchomić ponownie dla `OWNREG_toob*`.

## Metody wycofane

**Archiwum zamiast usuwania** (2026-12-05). Metoda wycofana z benchmarku trafia do
`src/quick_inference/archive.py` ([[archive]]): znika z rejestru, eksportów pakietu,
configów i testów, ale kod zostaje, żeby stare wyniki dało się odtworzyć i porównać.

**`ib_reg` (`IBRegression`)** (2026-12-05). Po kalibracji `pi_adj` to praktycznie
`glee_reg`: ta sama pętla i ten sam rozrzut `s_t`, mnożniki różnią się tylko kwantylem
t-Studenta zamiast normalnego. Przy `pi = 0,98`, `T = 501` stosunek mnożników IB / GLEE
spada od 1,2 (`t = 10`) do 1,06 (`t = 30`) i 1,015 (`t = 100`); po kalibracji
(`pi_adj` 0,984 / 0,9895) GLEE jest dla `t ≥ 45` nawet o 2–6% ostrożniejszy. W raporcie
z 30.11.2026 (8 zbiorów, 80 przebiegów) zgodność w `delta` i odsetek drzew różniły się
o 0,1–2 punkty procentowe (`pi = 0,98`: 0,989 / 28,9% wobec 0,990 / 30,0%); na
`check/regression` liczba drzew na próbkę obu metod miała korelację 0,998. Ta sama reguła
była dostępna jako `own_reg` z `nu0 = 0`; od 2026-12-14 `own_reg` używa mnożnika GLEE,
więc żadna metoda z rejestru jej nie ma.

## Analiza analysis2

**Jedyna analiza; `analysis/` usunięte (2026-12-17).** Pakiet `analysis/` (podsumowanie
w konsoli, raport z testami, krzywe koszt–zgodność, kontrola gwarancji) nie był już używany:
`analysis2` liczy metryki i testy dla wszystkich trzech zadań. Żeby nie utrzymywać dwóch
warstw liczących to samo, `analysis/` i jego notatki zostały usunięte (są w historii gita).
Wyników szybkich sprawdzeń (`configs/check/`) nie podsumowuje już żadne polecenie: czyta się
je czytnikami [[storage]] ([[Badania#Analiza interaktywna]]).

**Osobny pakiet bez kodu `analysis/`** (2026-12-05). [[binary_analysis]] liczy wszystko od
nowa z liczników pliku wyników i nie dzieli kodu z `analysis/`, więc może służyć do
sprawdzenia tamtej warstwy. Czytelność ma pierwszeństwo przed szybkością.

**12 wybranych wariantów zamiast rodzin (2026-12-07).** Analiza obejmuje tylko warianty
przy `pi = 0.98`, z kolejnością drzew `fixed` i kalibracją out-of-bag: `IB_pi98`,
`HYPER_pi98` i `_bal`, `OWN_lam{0.25,0.5,0.75}_pi98` (bez reguły GLEE), `GLEE_pi98`
(`min_votes = 15`), `MARGIN_k{-1,0,1,2}` i `MARGINWC_k2_norm`. Każdy wariant jest osobną
metodą w tabelach i testach, żeby było widać wpływ `prior_balance`, lambdy i `k`; to ten sam
zestaw co w `configs/time/binary/real.toml`. Odniesieniem testów par jest
`OWN_lam0.5_pi98`. Strojenie leave-one-fold-out i stały budżet (niżej) dotyczą
wcześniejszej wersji z rodzinami i nie są już liczone.

**Strojenie leave-one-fold-out (do 2026-12-07).** Plik zgodności ma predykcje tylko na foldach testowych,
bez osobnej części walidacyjnej (`val_size = 0.1` służy tylko wariantom `calib = "val"`).
Wariant dla foldu f jest więc wybierany na pozostałych foldach tego samego seeda: wybór
i ocena są na rozłącznych próbkach, a zbiór oceny się nie zmniejsza (podział testu na pół,
jak w usuniętym `analysis.evaluation.calibrate`, zmniejszałby go o połowę).

**Warunek wyboru: zgodność ≥ 0.98, a nie ΔAcc ≥ −0.5 pp.** Metody gwarantują zgodność
z pełnym lasem, a ΔAcc może być bliskie 0 przy dużej niezgodności, bo błędy metody
i pełnego lasu się znoszą. ΔAcc jest raportowane obok.

**Stały budżet bez interpolacji (do 2026-12-07).** Front Pareto rodziny ma 2–4 punkty, a często jeden
wariant dominuje wszystkie pozostałe (np. `wr = 0.98` przy `d_acc ≥ 0`). Interpolacja
liniowa między punktem pełnego lasu a takim wariantem dawałaby wartości dla wariantów,
których nie ma. Dlatego „strata przy WR = w” to najlepsza wartość wśród wariantów
z `wr ≥ w`.

**Czas tylko z pliku celu CZAS.** W `configs/agreement/` `n_repeats = 1`, więc `time_s` to
pojedynczy pomiar i analiza go nie używa. Tabela T6 (2026-12-07) bierze czasy
z `data/results/time/binary_real.parquet` (mediana z 5 uruchomień, jedna sesja), więc
obejmuje tylko 11 zbiorów rzeczywistych i 5 foldów. Przyspieszenie jest liczone na każdym
lesie osobno (czas `full_voting` / czas metody na tym samym podziale), a potem uśredniane;
obok średniej jest mediana i IQR, bo kilka zbiorów z bardzo wczesnym stopem zawyża średnią.

**Mały zakres, mało kodu.** Pierwsza wersja (~2100 linii) liczyła też:
- hiperobjętość frontu Pareto;
- korelacje właściwości zbiorów (przy n = 8 tylko opisowe);
- zbiory skrajne;
- wybór „oracle”;
- marginesy głosowania (to samo liczył `analysis/guarantee.py`);
- histogramy liczby drzew;
- osobne pliki `*_fmt.csv`.

Usunięte, żeby kod był krótki i czytelny (~800 linii). Zamiast plików `*_fmt.csv` główne
pliki CSV mają od razu jednostki w nazwach kolumn (`[%]`, `[pp]`).

**Osobne moduły na zadanie, wspólne testy (2026-12-16).** Wieloklasowe i regresja mają własne
[[multiclass_analysis]] i [[regression_analysis]], a nie przełączniki w [[binary_analysis]]:
różnią się metodami i metrykami jednego lasu, a testy i tabele są te same, więc są
w [[common]]. Po wydzieleniu pliki CSV analizy binarnej są identyczne co do bajtu.

**Regresja: `dev` w testach zamiast niezgodności.** Zgodność jest liczona z deltą danej metody,
więc metoda z większą deltą ma ją z definicji łatwiejszą. Odchylenie od pełnego lasu podzielone
przez odchylenie standardowe celu nie zależy od delty i daje się uśredniać po zbiorach.

## Strojenie hiperparametrów

**Usunięte (2026-12-17).** Pakiet `tuning/` (2026-12-14: bayesowskie strojenie parametrów
lasu na każdym zbiorze, Optuna z TPE, wewnętrzna walidacja 3-fold, tylko raport CSV, bez
wpływu na lasy benchmarku) i jego configi `configs/tuning/` zostały usunięte razem
z zależnością `optuna`. Nic w repozytorium z niego nie korzystało; kod i uzasadnienie
decyzji są w historii gita.

## Testy biblioteki

**Nowy zestaw testów tylko dla biblioteki (2026-12-02).** Poprzednie testy (164 przypadki)
obejmowały też konfigurację, zapis wyników, metryki i raport, a część wartości
oczekiwanych wynikała z kodu. Nowy zestaw sprawdza wejście i wyjście `quick_inference`
i każdą wartość oczekiwaną bierze ze źródła niezależnego od testowanego kodu
(scikit-learn, wzory z artykułów, rachunek ręczny, dokumentacja, gwarancje metod).
`.coveragerc` mierzy tylko bibliotekę (96%, a po odchudzeniu zestawu do najważniejszych
testów 2.12.2026: 73%). Testy zostały sprawdzone wstrzykiwaniem
błędów (23 z 23 wykryte). Szczegóły i uzasadnienie każdej decyzji: [[Testy#Decyzje]].
Konfiguracji benchmarku nic już nie sprawdza w `pytest`: błąd w `configs/*.toml` wychodzi
dopiero przy `python -m benchmark` (metody są budowane na starcie, przed liczeniem).
