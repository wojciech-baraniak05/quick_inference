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
mierzyłby głównie walidację. [[base#FastTree]] liczy klasę każdego liścia raz i robi samo
zejście po drzewie (`tree_.apply`) + odczyt z tablicy; wyniki są identyczne
z `tree.predict`. `X` jest zamieniane na `float32` raz na predykcję. Z `FastTree` korzysta
też `rf_sklearn` (od 2026-12-02): soft voting z prawdopodobieństw liści daje ten sam wynik
co `rf.predict`, a `rf.predict` dla jednej próbki kosztował ok. 10× więcej przez walidację
i joblib, więc `speedup_vs_rf` w scenariuszu `online` mierzył głównie narzut wywołania
scikit-learn, a nie regułę głosowania ([[voting#SklearnRF]]).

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
których drzewa nie widziały: [[oob]] (out-of-bag) albo [[validation]] (zbiór
walidacyjny). Oba dają dane w tym samym formacie, więc reszta metody się nie zmienia.

**Dwa tryby: `batch` i `online`.** Odpowiadają dwóm zastosowaniom (przetwarzanie wsadowe
vs serwowanie pojedynczych zapytań), w których ten sam algorytm daje bardzo różne
przyspieszenie ([[Badania#Batch a online]]).

**Trening na wszystkich rdzeniach, predykcja w jednym wątku.** `n_jobs=-1` przyspiesza
trening, potem `n_jobs=None` — inaczej `rf.predict` liczyłby równolegle, a nasze metody
sekwencyjnie, i porównanie czasu byłoby nieuczciwe ([[data#train_forest]]).

**Nowe instancje metod dla każdego lasu.** `fit(rf)` wiąże metodę z konkretnym lasem (np.
IB dobiera tablicę do `T` i `l`), więc `build_methods` jest wołane w pętli po seedach. Na
początku `testing.py` jest dodatkowe wywołanie tylko po to, by **błąd w configu wyszedł od
razu**, a nie po godzinie liczenia.

**Pomijanie metody zamiast przerywania.** Gdy dla zbioru brakuje tablicy (np. 5 klas),
`testing.py` łapie wyjątek z `fit`, wypisuje ostrzeżenie i liczy pozostałe metody. Jedno
wywołanie obejmuje więc zbiory o różnej liczbie klas.

**Benchmark nie liczy metryk.** Do pliku idą tylko dane surowe (predykcje, liczby drzew,
czasy); metryki liczy `analysis/`. Poprawka albo nowa metryka obejmuje więc stare
przebiegi bez ponownego liczenia ([[Formaty danych#Plik wyników]]).

**Kolumny porównawcze tylko, gdy jest punkt odniesienia.** `*_rf` tylko z `rf_sklearn`,
`*_full` tylko z `full_voting` / `full_averaging`. Brak kolumny jest bezpieczniejszy niż
wartość, która nic nie znaczy.

**Jeden seed na powtórzenie.** Ten sam seed steruje podziałem danych i losowością lasu,
więc przebieg `(dataset, seed, fold)` jest w pełni powtarzalny.

**Podział `methods/` – `benchmarking/` – `analysis/`.** Metody nie wiedzą nic o mierzeniu,
benchmark nic o `config.toml`, a benchmark nie zna metryk. Nową metodę dodaje się bez
dotykania benchmarku; benchmarku można używać bez configu, np. w notebooku
([[Architektura]]).

**Konwencja nazw.** Identyfikatory w kodzie i wszystko, co kod wypisuje, są po angielsku;
komentarze, docstringi i dokumentacja po polsku. Klasy w PascalCase, funkcje i zmienne
w snake_case. Wyjątek: klucz `prog` w plikach `.npz`, zostawiony dla zgodności z
istniejącymi tablicami.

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
(`balanced_accuracy` / `r2`) i przyspieszenie ([[stat_tests]], [[report]]).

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
