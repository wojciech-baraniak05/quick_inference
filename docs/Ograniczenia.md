---
tags: [ograniczenia]
aliases: [Pułapki]
---

# Ograniczenia i pułapki

1. **Zadanie ustawia się ręcznie.** `benchmark.task` decyduje, czy powstaje
   `RandomForestClassifier`, czy `RandomForestRegressor`; kod nie zgaduje tego z danych.
   Zbiór regresyjny przy `task = "classification"` zrobi z każdej unikalnej wartości
   `target` osobną klasę. Jedno uruchomienie benchmarku to jedno zadanie.

2. **Liczba klas a tablice IB / HYPER.** Rekurencja odwiedza rzędu `C(T+l, l)` stanów:

   | T | l | stany | praktycznie |
   |---|---|---|---|
   | 501 | 2 | ~126 tys. | ułamek sekundy |
   | 501 | 3 | ~21 mln | ok. 1,5 min |
   | 501 | 4 | ~2,7 mld | **niewykonalne** przez `generate_table` (pamięć cache); gotowe tablice są w repozytorium |
   | 51 | 4 | ~341 tys. | szybko |
   | 51 | 5 | ~3,8 mln | do zrobienia |

   Przy `T = 501` IB z tablicą dla wszystkich klas działa dla 2–4 klas (tablice `L2`, `L3`,
   `L4` w repozytorium), a HYPER i OWN dla 2–3 (2 mln komórek a priori). Dla większej
   liczby klas metoda jest
   **pomijana z ostrzeżeniem** (`skip IB_pi98 on <zbiór> (shown once): threshold table not
   found …`), a reszta benchmarku idzie dalej. Rozwiązanie: `multiclass = 2` albo `3`
   ([[Opcje wspólne#multiclass]]) albo mniejsze `n_trees`.

   `multiclass = k` ma te same limity, tylko dla `k` zamiast `l`: przy `T = 501` IB ma
   w repozytorium tablice `L2`, `L3` i `L4`, a `k >= 5` jest niewykonalne; HYPER i OWN
   przechodzą `k <= 3`, ale przy `k = 3` `fit` trwa ok. 12 s na każdą klasę lasu (26 klas:
   5,5 min na wariant). **`rivals = "identified"` (HYPER, OWN)
   liczy się długo:** osobna tablica `hyper_table` dla każdego podzbioru `k` klas
   obecnego w danych kalibracji, czyli do `C(l, k)` tablic zamiast `l` (20 klas, `k = 3`:
   do 1140), i tyle samo pamięci ([[Opcje wspólne#rivals (HYPER, OWN)]]).

3. **Duże zbiory.** Zbiory rzeczywiste są przycinane do 100 000 wierszy przy pobieraniu
   ([[Zbiory danych]]; SUSY ma ich 5 mln), syntetyczne `*_large` mają po 500 000.
   Przy 5 × 5 walidacji krzyżowej celu zgodności każdy zbiór to 25 lasów (z `val_size`
   i wariantami `class_weight` więcej), a każda próbka jest w teście pięć razy, więc pełny
   `configs/agreement/<zadanie>/all.toml` liczy się wiele godzin. Nowy zbiór najpierw
   sprawdź z jednym seedem.

4. **Pomiar czasu jest zaszumiony.** Czas to mediana z `n_repeats` pomiarów (w domyślnym
   `config.toml` 4, w configach `*_simple` 2). Do wyników końcowych zwiększ tę wartość i nie obciążaj komputera w trakcie. Wszystkie metody działają
   w jednym wątku ([[Decyzje projektowe]]).

5. **Parzyste `T`.** Przy parzystej liczbie drzew możliwy jest remis. `full_voting`
   wybiera wtedy klasę o niższym indeksie, a IB i HYPER traktują remis jako przegraną
   lidera. Dla klasyfikacji binarnej używaj nieparzystego `T` (501, 51).

6. **`pi` to nie zawsze gwarancja.** IB: w ramach modelu urny, dla każdej próbki.
   HYPER / OWN: średnio po próbkach (klasa rzadka może tracić). MARGINPI: zgodność
   zmierzona na zbiorze kalibracyjnym (estymata punktowa); MARGIN z artykułu nie ma `pi`.
   `multiclass = k < l` to przybliżenie (pomija klasy dalsze niż `k`-ta). Regresja:
   zakłada normalne i niezależne wyjścia drzew. Zawsze sprawdzaj
   `agree_full` (i `agree_full_minclass`).

7. **Prywatne API scikit-learn.** Indeksy bootstrapu (`rf._get_estimators_indices()`)
   i liczba wierszy uczących (`rf._n_samples`) są czytane z prywatnych atrybutów
   ([[calib_data]]). Po zmianie wersji scikit-learn mogą wymagać poprawki.

8. **Dwa pliki z pakietami.** `requirements.txt` to pakiety benchmarku (numpy, pandas,
   pyarrow, scikit-learn, scipy), `requirements-dev.txt` dokłada ipykernel, matplotlib,
   seaborn i narzędzia testów. Przypięte są tylko te pakiety; zależności pośrednie dobiera
   `pip`. Wymagany Python 3.12+ (przypięte numpy i scipy nie wspierają 3.11). Nie nadpisuj
   tych plików przez `pip freeze > requirements.txt` — w PowerShell daje to plik UTF-16
   z całym środowiskiem.
