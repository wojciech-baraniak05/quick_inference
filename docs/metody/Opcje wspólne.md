---
tags: [metoda, konfiguracja]
aliases: [order, multiclass, rivals, calib]
---

# Opcje wspólne dla wielu metod

Te ustawienia działają tak samo w kilku metodach: kolejność drzew (`order`), reguła dla
wielu klas (`multiclass`, w HYPER / OWN z `rivals`) i źródło danych kalibracyjnych (`calib`). Pochodzą z dokumentu
projektu, nie z artykułów metod.

| Opcja | IB | HYPER | GLEE | MARGIN, MARGINPI, MARGINWC | OWN | SOFTMAX | `*_reg` |
|---|---|---|---|---|---|---|---|
| `order`, `seed` | ✓ | ✓ | ✓ (domyślnie `random`) | — | ✓ | ✓ | ✓ |
| `multiclass` | ✓ | ✓ | zawsze `k = 2` | — (dowolne `l`) | ✓ | — (suma po wszystkich rywalach) | — |
| `rivals` | — | ✓ | — | — | ✓ | — | — |
| `calib` | — (bez danych) | ✓ | — (bez danych) | ✓ | ✓ | ✓ (OOB: urny z głosów) | — (`own_reg`: zawsze OOB) |
| `name`, `enabled` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

## order

W jakiej kolejności próbka odpytuje drzewa.

| Wartość | Kolejność | Koszt predykcji | Przyrostek |
|---|---|---|---|
| `"fixed"` (domyślnie) | `rf.estimators_` | najtańszy | brak |
| `"shuffled"` | jedna losowa permutacja lasu z `seed`, wspólna dla wszystkich próbek (kolejność z dokumentu projektu) | jak `fixed` | `_shuf` |
| `"random"` | osobna losowa permutacja dla każdej próbki | batch wyraźnie wolniejszy (ok. 10× przy 501 drzewach), online prawie bez narzutu | `_rand` |

**Dlaczego domyślnie `fixed`.** Model urny zakłada, że kolejne głosy są wymienialne.
Drzewa lasu losowego są uczone niezależnie, więc ich kolejność w lesie jest już losowa.
Sortowanie drzew np. po trafności złamałoby to założenie (dlatego MARGIN, który sortuje,
nie korzysta z modelu urny; MARGINPI i MARGINWC mają `pi`, ale `N*` dobierają na zbiorze
kalibracyjnym dla rankingu). Wyjątek to GLEE: jego przedział opisuje losową próbę drzew dla każdej
próbki (algorytm 2 artykułu), więc domyślnie ma `random` i `seed = 0`.

**Pułapka `random`.** Generator losowy jest tworzony w `fit` i zużywany przez kolejne
predykcje, więc poza benchmarkiem wynik zależy od tego, ile predykcji wykonano wcześniej.
Benchmark cofa generator do stanu po `fit` przed każdym pomiarem ([[base#reset_rng]]),
więc tam wynik nie zależy od `n_repeats` ani od kolejności scenariuszy (od 2026-12-02;
starsze pliki wyników tak). `shuffled` tej wady nie ma w ogóle.

Przy `fixed` wszystkie próbki pytają te same pierwsze drzewa, więc błędy jednego lasu są
skorelowane: pojedynczy las może wypaść gorzej niż średnia (widać to w regresji,
[[regression#Wynik kalibracji na danych]]).

## multiclass

Jak metoda radzi sobie z więcej niż dwiema klasami.

- `"full"` (domyślnie): tablica progów dla wszystkich klas naraz. Dokładna, ale ma rzędu
  `(T+1)^(l−1)` komórek: przy 501 drzewach działa dla 2–3 klas (IB: 2–4). Przy większej
  liczbie klas metoda jest pomijana z ostrzeżeniem.
- `k` (liczba `>= 2`): warunek stopu tylko dla **lidera i `k − 1` najsilniejszych rywali**
  `(t_1, …, t_k)`, na tablicach dla `k` klas, tak jakby wszystkie pozostałe głosy miały
  trafić do tych `k` klas. Działa dla dowolnej liczby klas lasu; przy `l <= k` tablica jest
  dla `l` klas. Przyrostek `_top{k}` (ustalone `k` z configu, nie zależy od zbioru).
  - IB: tablica `T{T}_L{k}_pi….npz` (w repozytorium dla 501 drzew: `L2`, `L3`
    i `L4`; `k >= 5` jest niewykonalne),
  - HYPER i OWN: a priori dla każdej klasy prowadzącej z próbek kalibracyjnych, w których ta
    klasa była w pierwszej `k` (założenie projektu — artykuł HYPER tego nie definiuje).
    Rywali opisuje opcja `rivals` (niżej). Limit `MAX_CELLS` dotyczy `(T+1)^(k−1)`, więc przy
    501 drzewach `k <= 3`, a przy `k = 3` `fit` trwa ok. 12 s na każdą klasę lasu,
  - GLEE działa zawsze z `k = 2`.
- `"pair"`: dawna nazwa `k = 2` (lider i druga klasa), nadal przyjmowana; przyrostek `_top2`.

**Koszt przybliżenia.** `k < l` nie uwzględnia, że wygrać może klasa dalsza niż `k`-ta, więc
`agree_full` może spaść poniżej `pi` na zbiorach z wieloma klasami o podobnej liczbie
głosów — trzeba to sprawdzać w wynikach. Większe `k` jest ostrożniejsze (zwykle więcej
drzew, `agree_full` bliżej `pi`). Dla 2 klas i nieparzystego `T` `k = 2` daje to samo co
`"full"`; w IB `k = l` daje zawsze to samo co `"full"`.

### rivals (HYPER, OWN)

Jak a priori traktuje `k − 1` rywali lidera przy `multiclass = k` (przy `"full"` opcja nie
ma sensu i daje błąd).

| Wartość | A priori i tablice | Koszt | Przyrostek |
|---|---|---|---|
| `"anonymous"` (domyślnie) | jedno a priori na klasę lidera, rywale bez tożsamości (rozkład symetryczny względem rywali); dla `k = 2` dokładnie dawne `pair` | `l` tablic `(T+1)^(k−1)` | brak |
| `"identified"` | osobne a priori i tablica dla każdego podzbioru `k` klas, który był pierwszą `k` którejś próbki kalibracyjnej; podzbiory bez próbek dostają tablicę z jednostajnego a priori (reguła IB) | do `C(l, k)` tablic `k · (T+1)^(k−1)` | `_id` |

**`rivals = "identified"` liczy się długo.** Każdy podzbiór to osobne wywołanie
`hyper_table`, więc przy wielu klasach `fit` trwa wielokrotnie dłużej niż przy
`"anonymous"` (np. 20 klas, `k = 3`: do 1140 tablic zamiast 20) i zajmuje odpowiednio więcej
pamięci. Próbki, w których pierwsza `k` zawiera klasę bez głosów, nie trafiają do a priori
(przynależność takiej klasy jest przypadkowa).

## calib

Na jakich danych metoda się kalibruje (a priori w HYPER / OWN, ranking i `N*` w MARGIN,
`beta` w SOFTMAX).

| Wartość | Dane | Plusy | Minusy |
|---|---|---|---|
| `"oob"` (domyślnie) | próbki uczące oceniane tylko przez drzewa, które ich nie widziały (ok. 37% lasu na próbkę) | nie trzeba odkładać danych; cały zbiór uczący idzie do lasu | las musi mieć `bootstrap=True`; mniej głosów na próbkę |
| `"val"` | zbiór walidacyjny odłożony z danych uczących przed treningiem lasu; głosują **wszystkie** drzewa | głosy jak na danych testowych; bliżej artykułu MARGIN | las uczy się na mniejszej części danych |

Wymaga `benchmark.val_size > 0` ([[Konfiguracja#Zbiór walidacyjny]]); bez tego metoda
z `calib = "val"` jest pomijana z komunikatem. Przyrostek `_val`, więc obie wersje mogą
stać obok siebie w jednym benchmarku. `benchmark.val_forest` decyduje, czy metody OOB
dostają osobny las uczony na całej części uczącej (`"separate"`, domyślnie), czy ten sam
las bez zbioru walidacyjnego (`"shared"`).

## name, enabled

- `name`: własna nazwa w wynikach. Nazwy muszą być unikalne — dwa bloki tej samej metody
  z tymi samymi parametrami wymagają różnych `name`.
- `enabled = false`: wyłącza blok bez kasowania.

Domyślna nazwa składa się z przedrostka metody, poziomu i przyrostków opcji, np.
`HYPER_pi98_top2_mass_val_rand`, `HYPER_pi98_top3_id`.

## W kodzie

- [[base#TreeOrder]] — walidacja `order`, generator, permutacje, grupowanie próbek po drzewie
- [[base#stop_top]] — reguła lidera i `k − 1` rywali (IB; GLEE z `k = 2`)
- [[hyper#topk_prior]], [[hyper#subset_priors]] — a priori HYPER / OWN dla `multiclass = k`
- [[calib_data]], [[calib_data#Zbiór walidacyjny]] — dane kalibracyjne
- [[methods#methods_for_forest]] — podział metod między lasy
