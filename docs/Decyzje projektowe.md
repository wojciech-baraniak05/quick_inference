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

**Jeden seed na przebieg.** Ten sam seed steruje podziałem train/test i losowością lasu,
więc przebieg `(dataset, seed)` jest w pełni powtarzalny.

**Podział `methods/` – `benchmarking/` – `analysis/`.** Metody nie wiedzą nic o mierzeniu,
benchmark nic o `config.toml`, a benchmark nie zna metryk. Nową metodę dodaje się bez
dotykania benchmarku; benchmarku można używać bez configu, np. w notebooku
([[Architektura]]).

**Konwencja nazw.** Identyfikatory w kodzie i wszystko, co kod wypisuje, są po angielsku;
komentarze, docstringi i dokumentacja po polsku. Klasy w PascalCase, funkcje i zmienne
w snake_case. Wyjątek: klucz `prog` w plikach `.npz`, zostawiony dla zgodności z
istniejącymi tablicami.
