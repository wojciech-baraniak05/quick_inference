---
tags: [metoda, konfiguracja]
aliases: [order, multiclass, calib]
---

# Opcje wspólne dla wielu metod

Trzy ustawienia działają tak samo w kilku metodach: kolejność drzew (`order`), reguła dla
wielu klas (`multiclass`) i źródło danych kalibracyjnych (`calib`). Pochodzą z dokumentu
projektu, nie z artykułów metod.

| Opcja | IB | HYPER | GLEE | MARGIN, MARGINPI, MARGINWC | OWN | `*_reg` |
|---|---|---|---|---|---|---|
| `order`, `seed` | ✓ | ✓ | ✓ (domyślnie `random`) | — | ✓ | ✓ |
| `multiclass` | ✓ | ✓ | zawsze „pair” | — (dowolne `l`) | ✓ | — |
| `calib` | — (bez danych) | ✓ | — (bez danych) | ✓ | ✓ | — (`own_reg`: zawsze OOB) |
| `name`, `enabled` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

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
predykcje, więc wynik zależy od tego, ile predykcji wykonano wcześniej (kolejność
scenariuszy, `n_repeats`). `shuffled` tej wady nie ma.

Przy `fixed` wszystkie próbki pytają te same pierwsze drzewa, więc błędy jednego lasu są
skorelowane: pojedynczy las może wypaść gorzej niż średnia (widać to w regresji,
[[regression#Wynik kalibracji na danych]]).

## multiclass

Jak metoda radzi sobie z więcej niż dwiema klasami.

- `"full"` (domyślnie): tablica progów dla wszystkich klas naraz. Dokładna, ale ma rzędu
  `(T+1)^(l−1)` komórek: przy 501 drzewach wykonalna tylko dla 2–3 klas. Dla 4+ klas
  metoda jest pomijana z ostrzeżeniem.
- `"pair"`: warunek stopu tylko dla **lidera i drugiej klasy** `(t_1, t_2)`, na tablicach
  binarnych, tak jakby wszystkie pozostałe głosy miały trafić do tej pary. Działa dla
  dowolnej liczby klas.
  - IB: tablica binarna `T{T}_L2_pi….npz` (jest w repozytorium dla 501 drzew),
  - HYPER i OWN: binarne a priori dla każdej klasy prowadzącej z próbek OOB, w których ta
    klasa była w pierwszej dwójce (założenie projektu — artykuł HYPER tego nie definiuje),
  - GLEE działa tak zawsze.

**Koszt przybliżenia.** `"pair"` nie uwzględnia, że wygrać może klasa dalsza niż druga, więc
`agree_full` może spaść poniżej `pi` na zbiorach z wieloma klasami o podobnej liczbie
głosów — trzeba to sprawdzać w wynikach. Dla 2 klas i nieparzystego `T` daje to samo co
`"full"`. Przyrostek `_pair`.

## calib

Na jakich danych metoda się kalibruje (a priori w HYPER / OWN, ranking i `N*` w MARGIN).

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
`HYPER_pi98_pair_mass_val_rand`.

## W kodzie

- [[base#TreeOrder]] — walidacja `order`, generator, permutacje, grupowanie próbek po drzewie
- [[base#stop_pair]] — reguła pary
- [[oob]], [[validation]] — dane kalibracyjne
- [[registry#methods_for_forest]] — podział metod między lasy
