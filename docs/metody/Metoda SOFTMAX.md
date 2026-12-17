---
tags: [metoda, klasyfikacja]
aliases: [SOFTMAX, SOFTMAX_pi98, SOFTMAX_pi98_soft, softmax]
źródło: "metoda własna; reguła stałej przewagi: Daghero i in., VLSI-SoC 2021 (score margin), Schwing i in., CVPR 2011 (porównanie z SPRT)"
---

# SOFTMAX (softmax głosów z kalibrowaną temperaturą)

## W skrócie

Drzewa głosują po kolei, a głosy przechodzą przez **softmax z odwrotnością temperatury
`beta`**. Gdy prawdopodobieństwo lidera osiągnie `pi`, głosowanie się kończy. Dla dwóch
klas to po prostu **stały próg przewagi głosów** `⌈logit(pi) / beta⌉`. Temperatura nie
jest zgadywana: `beta` jest kalibrowana na danych tak, żeby zgodność z pełnym lasem na
zbiorze kalibracyjnym była `≥ pi`. Metoda najtańsza w predykcji (jedno `exp` na klasę),
punkt odniesienia dla metod, które modelują niepewność każdej próbki (IB, HYPER).

## Jak działa

**Reguła stopu.** Dla głosów `v` (liczba drzew na klasę) i lidera `c`:

```
P(c) = exp(beta v_c) / Σ_j exp(beta v_j) ≥ pi
     ⇔ Σ_j exp(−beta (v_c − v_j)) ≤ 1 / pi
```

Remis lidera daje w sumie drugą jedynkę, więc nigdy nie stopuje. Dla dwóch klas warunek
to `v_c − v_rywal ≥ logit(pi) / beta`, np. przy `beta = 1`, `pi = 0,95`: przewaga 3
(`ln 19 ≈ 2,94`).

**Interpretacja.** Softmax z `beta = ln(q / (1 − q))` to dokładnie posterior „która klasa
jest prawdziwa”, jeśli każde drzewo niezależnie głosuje na nią z prawdopodobieństwem `q`
(dla `l` klas: `beta = ln(q (l − 1) / (1 − q))`). Zwykły softmax licznika (`beta = 1`)
zakłada więc `q ≈ 0,73` dla każdej próbki. Na próbce trudnej (`q` bliskie 0,5) przewaga 3
pojawia się przypadkiem (ruina gracza: przy `q = 0,55` ok. 35% stopów po złej stronie),
stąd kalibracja `beta`.

**Kalibracja (`fit`, `beta = None`).**
1. **Trajektorie.** Dla `n_calib` próbek uczących głosy out-of-bag przeskalowane do `T`
   (jak a priori HYPER, metoda największych reszt) tworzą urnę `T` kul; trajektoria to
   losowanie z niej bez zwracania. Przy `calib = "val"`: prawdziwe predykcje drzew na
   zbiorze walidacyjnym, w kolejności odpytywania (`order`).
2. **Próg każdego stanu.** Dla stanu (głosy po `k` drzewach) `beta*` to najmniejsza
   `beta`, przy której stan stopuje (dwie klasy: `logit(pi) / przewaga`, więcej: metoda
   Newtona). Próbka stopuje przy danej `beta` w pierwszym stanie z `beta* ≤ beta`, więc
   liczą się tylko stany, w których bieżące minimum `beta*` spada.
3. **Krzywa zgodności.** Jeden przebieg po zdarzeniach posortowanych po `beta*` daje
   zgodność z głosowaniem wszystkich drzew dla **każdej** `beta`.
4. **Wybór.** Największa `beta`, przy której zgodność jest `≥ pi` dla niej i każdej
   mniejszej (`bound = "cp"`: górna granica Cloppera-Pearsona odsetka niezgodnych
   `≤ 1 − pi`); wynik tuż pod pierwszym złym progiem. Krzywa jest liczona raz na las
   i wspólna dla wariantów różniących się tylko `bound` (przy OOB także `order`).

**Predykcja.** Jak IB: drzewo po drzewie, stop przy spełnionej regule (pętla
[[base#SequentialPruning]]).

**Soft voting (`voting = "soft"`, sugestia własna).** Zamiast liczby głosów `v` reguła
dostaje sumę prawdopodobieństw klas z liści odpytanych drzew `S` (jak `rf.predict`):
stop, gdy `Σ_j exp(−beta (S_c − S_j)) ≤ 1 / pi`, a predykcja to argmax `S`. Kalibracja
szuka zgodności z **soft votingiem całego lasu** (`rf.predict`, `rf_sklearn`), a nie
z `full_voting`, tak jak `GLEE_soft`. Trajektorie:
- `calib = "oob"`: urna próbki z `m` drzewami OOB zawiera rozkład klas liścia każdego z nich
  `⌊T/m⌋` albo `⌈T/m⌉` razy (metoda największych reszt przy równych wagach), a trajektoria
  to losowanie z urny bez zwracania. To ta sama idea co urna z głosów w wersji hard.
  **Poprawka rozrzutu:** urna ma tylko `m ≈ 0,37 T` różnych wektorów, więc wariancja jej
  populacji (dzielnik `m`) to w oczekiwaniu `(m − 1)/m` wariancji drzew, a populacji `T`
  drzew lasu `(T − 1)/T`. Bez poprawki kroki urny są za mało losowe, więc mniej próbek
  stopuje po złej stronie i `beta` wychodzi za duża. Dlatego odchylenia każdego wkładu od
  średniej urny są mnożone przez `c = √(m (T − 1) / ((m − 1) T))` (`m = 1`: `c = 1`). Stan
  po `k` losowaniach to `c S_k + k (1 − c) S̄`, a pełne głosowanie urny się nie zmienia.
- `calib = "val"`: rozkłady klas liści każdego drzewa na zbiorze walidacyjnym, w kolejności
  odpytywania (bez poprawki, bo głosują prawdziwe drzewa).

Wszystkie kroki kalibracji (`beta*` stanu, krzywa, wybór) działają bez zmian na przewagach
rzeczywistych. Przy drzewach bez limitu głębokości liście są czyste, więc soft = hard.

**Czy obliczenia da się zastąpić tablicą?**
- *Predykcja hard:* już jest tablicą. Przewagi są całkowite z `0..T`, więc `_fit` liczy
  raz `exp(−beta d)` i reguła tylko indeksuje. Dalej można by zapisać obszar stopu jak IB
  (`threshold[t2..tk]`, dla dwóch klas jeden próg przewagi `⌈logit(pi) / beta⌉`), ale to
  nadal `O(l)` indeksowania na krok, więc zysku nie ma wobec przejścia drzewa.
- *Predykcja soft:* przewagi są rzeczywiste, więc tablica po przewadze nie działa. Zostaje
  `l` wywołań `exp` na aktywną próbkę na krok, mało wobec `tree.apply`. Iloczyn
  stablicowanych `exp(beta p)` z liści grozi przepełnieniem (`beta · T`) i nic nie daje.
- *Kalibracja:* `beta` zależy od danych (od tego, jak trudne są próbki), więc nie da się
  jej policzyć z góry jak tablic IB, które zależą tylko od `T`, `l` i `pi`, bo IB ma model
  a priori. Stablicować można tylko `beta*` stanu (dwie klasy: `logit(pi) / d`, trzy klasy:
  `(T+1)²` pierwiastków zamiast metody Newtona). Przyspieszyłoby to tylko `fit` wersji hard,
  który przy 501 drzewach i 20 000 próbkach trwa ok. 1–5 s.

## Parametry

| Parametr  | Domyślnie | Co zmienia                                                                                  | Więcej drzew, gdy…           | Przyrostek nazwy | Źródło          |
| --------- | --------- | ------------------------------------------------------------------------------------------- | ---------------------------- | ---------------- | --------------- |
| `pi`      | `0.99`    | wymagane prawdopodobieństwo lidera w softmaksie i zgodność na kalibracji, `(0,5; 1)`        | `pi` rośnie                  | `_pi98`          | —               |
| `beta`    | `None`    | liczba: stała odwrotność temperatury bez kalibracji (ablacja: `beta = 1` to zwykły softmax) | `beta` maleje                | `_b1`            | Daghero i in.   |
| `calib`   | `"oob"`   | `"val"`: trajektorie z predykcji na zbiorze walidacyjnym zamiast urn z głosów OOB           | —                            | `_val`           | [[Opcje wspólne#calib]] |
| `bound`   | `"point"` | `"cp"`: zgodność przez jednostronną 95% granicę Cloppera-Pearsona, z zapasem na błąd próby | `"cp"`, mały zbiór kalibracji | `_cp`            | sugestia własna |
| `voting`  | `"hard"`  | `"soft"`: reguła na sumach prawdopodobieństw klas z liści, kalibracja pod `rf.predict`      | —                            | `_soft`          | sugestia własna |
| `n_calib` | `20000`   | ile próbek kalibracji; `None` = wszystkie                                                   | —                            | —                | kod             |
| `order`, `seed` | `"fixed"`, `None` | kolejność drzew ([[Opcje wspólne#order]]); przy `calib = "oob"` kalibracja jej nie używa | — | `_shuf`, `_rand` | kod |
| `name`    | auto      | własna nazwa                                                                                | —                            | —                | kod             |

`calib` i `bound` działają tylko z `beta = None` (inaczej `ValueError`). Metoda ma
atrybut `pi`, więc podsumowanie sprawdza `agree_full ≥ pi`; dla `beta` podanej wprost to
sprawdzenie pokazuje, jak daleko zwykły softmax jest od obietnicy.

```toml
[[methods]]
type = "softmax"
pi = 0.98                 # SOFTMAX_pi98
# beta = 1.0              # SOFTMAX_pi98_b1: bez kalibracji
# calib = "val"           # SOFTMAX_pi98_val
# bound = "cp"            # SOFTMAX_pi98_cp
# voting = "soft"         # SOFTMAX_pi98_soft
```

## Różnice względem oryginału

Metoda własna. Najbliższe prace stosują stały próg bez interpretacji i bez kalibracji
pod zgodność:

| Praca | Tutaj | Rodzaj |
|---|---|---|
| Daghero i in. 2021: suma prawdopodobieństw drzew, stop przy `top1 − top2 > α`, `α` przesuwane na zbiorze walidacyjnym pod trafność | hard voting; próg przez `beta` i `pi`; `beta` kalibrowana pod zgodność z pełnym lasem | zmiana |
| Schwing i in. 2011: SPRT ma obszar stopu `A ≤ k2 − k1 ≤ B` (porównanie z ich regułą betową) | to ten sam obszar; softmax dodaje wiele klas (suma po rywalach) | uogólnienie |
| — | kalibracja na urnach z głosów OOB, a nie na uciętych trajektoriach OOB | sugestia własna |

## Czego się spodziewać

Sprawdzenie na małym configu (51 drzew, 1 seed × 2 foldy, `imbalanced`, `hard_nonlinear`,
`noisy_labels` i ich wersje wieloklasowe, `pi = 0,95`, batch):

| Wariant | 2 klasy: drzewa / `agree_full` | wiele klas: drzewa / `agree_full` | przebiegi z `agree_full < pi` |
|---|---|---|---|
| `SOFTMAX_pi95` | 7,6 / 0,972 | 16,7 / 0,960 | 0 / 12 |
| `SOFTMAX_pi95_cp` | 7,6 / 0,972 | 17,1 / 0,963 | 0 / 12 |
| `SOFTMAX_pi95_b1` | 5,0 / 0,944 | 14,8 / 0,940 | 7 / 12 (do 0,887 na `multi_hard_nonlinear`) |
| `SOFTMAX_pi95_val` | 7,4 / 0,957 | 16,6 / 0,952 | 3 / 12 (0,946–0,949) |
| `IB_pi95` | 8,9 / 0,979 | — (brak tablic dla 4–5 klas) | 0 / 6 |
| `HYPER_pi95` | 7,4 / 0,974 | 18,4 / 0,982 (2 zbiory) | 0 / 10 |

- Kalibrowana `beta` dotrzymuje `pi` przy liczbie drzew zbliżonej do HYPER. Zwykły softmax
  (`beta = 1`) jest za agresywny na trudnych zbiorach, zgodnie z analizą wyżej.
- **Kalibracja na uciętych trajektoriach OOB zawyża zgodność.** Na próbkę uczącą głosuje
  ok. 37% lasu; próbka, która w tym czasie nie stanie, liczyłaby się jako zgodna. Przy 3
  klasach i 51 drzewach dawało to `agree_full` 0,922 zamiast 0,95. Urny z głosów OOB
  usuwają ten efekt: `beta` wychodzi bliska kalibracji na zbiorze walidacyjnym.
- `pi` jest spełniane na zbiorze kalibracyjnym, średnio po próbkach; przy małym zbiorze
  walidacyjnym zgodność na teście bywa trochę poniżej (`_val`, 10% danych). `bound = "cp"`
  dodaje zapas.
- Reguła nie zależy od `T` (nie wie, ile drzew zostało), więc nie korzysta z tego, że
  wynik bywa już przesądzony, jak IB.
- `fit` trwa poniżej sekundy przy 51 drzewach; działa dla dowolnej liczby klas, bez tablic.

**Soft voting** (te same zbiory, 51 drzew, `max_depth = 5`, 1 seed × 2 foldy, `pi = 0,95`,
bez zbioru walidacyjnego, więc lasy uczone na innych danych niż w tabeli wyżej; zgodność
wersji soft z `rf_sklearn`, hard z `full_voting`):

| Wariant | 2 klasy: drzewa / zgodność | wiele klas: drzewa / zgodność | przebiegi ze zgodnością `< pi` |
|---|---|---|---|
| `SOFTMAX_pi95` | 7,0 / 0,968 | 14,6 / 0,955 | 1 / 12 (0,949) |
| `SOFTMAX_pi95_soft` | 5,3 / 0,961 | 12,9 / 0,951 | 4 / 12 (0,944–0,948) |
| `SOFTMAX_pi95_cp_soft` | 5,5 / 0,963 | 13,4 / 0,956 | 2 / 12 (0,948–0,950) |
| `GLEE_pi95_soft_rand` | 17,3 / 0,989 | 20,8 / 0,977 | 0 / 12 |

- Wersja soft pyta o 12–25% mniej drzew niż hard. Bez poprawki rozrzutu urny dawała
  5,1 / 12,6 drzewa i 7 / 12 przebiegów poniżej `pi` (0,941–0,949).
- **Skąd brały się przebiegi poniżej `pi`** (osobne sprawdzenie: 30 przebiegów, czyli
  `hard_nonlinear`, `noisy_labels`, `multi_imbalanced`, `multi_hard_nonlinear`,
  `multi_noisy_labels`, 3 seedy × 2 foldy, podział 50/50). Odniesieniem była „wyrocznia”:
  `beta` skalibrowana na **samym zbiorze testowym** przy losowej kolejności drzew. Mimo to
  w predykcji ze stałą kolejnością dała zgodność `< pi` w 15 z 30 przebiegów. Przy
  `order = "fixed"` wszystkie próbki dzielą te same pierwsze drzewa (wersja soft stopuje
  po kilku), a cel punktowy leży dokładnie na `pi`. Zgodność na teście waha się więc wokół
  `pi` i mniej więcej połowa przebiegów wypada pod nim. To cecha celu punktowego, nie
  obciążenie. W wersji hard nie widać tego, bo progi przewagi są całkowite i dają zapas.
- **Obciążenie dawała urna.** Urny z losowego 37-procentowego podzbioru drzew każdej
  próbki testowej dawały `beta` średnio o ok. 2% większą niż wyrocznia (OOB tyle samo),
  czyli 18–22 z 30 przebiegów pod `pi`. Z poprawką rozrzutu `beta` z OOB wypada średnio
  ok. 1,6% poniżej wyroczni, a liczba przebiegów pod `pi` spada z 22 do 16 (wyrocznia: 15).
  Przy `order = "random"` w predykcji spadek jest z 19 do 11.
  Poprawka `√(m/(m − 1))` bez czynnika `(T − 1)/T` przesadzała (`beta` o 2–4% za mała).
- Zapas na wahania daje `bound = "cp"`, choć tylko częściowo, bo granica Cloppera-Pearsona
  uwzględnia losowość zbioru kalibracyjnego, a nie wybór pierwszych drzew. Pewniej działa
  `calib = "val"` z tą samą kolejnością drzew co predykcja.

## W kodzie

[[softmax]] (`src/quick_inference/softmax.py`): `SoftmaxStop`, `min_beta`,
`urn_trajectories`, `urn_leaf_trajectories`, `urn_scale`, `change_points`, `choose_beta`,
`calibrate_beta`; liście dla soft votingu: [[calib_data#calibration_leaf_ids]]. Testy: [[Testy#test_softmax.py — SOFTMAX]].
