---
tags: [metoda, klasyfikacja]
aliases: [SOFTMAX, SOFTMAX_pi98, softmax]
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

## Parametry

| Parametr  | Domyślnie | Co zmienia                                                                                  | Więcej drzew, gdy…           | Przyrostek nazwy | Źródło          |
| --------- | --------- | ------------------------------------------------------------------------------------------- | ---------------------------- | ---------------- | --------------- |
| `pi`      | `0.99`    | wymagane prawdopodobieństwo lidera w softmaksie i zgodność na kalibracji, `(0,5; 1)`        | `pi` rośnie                  | `_pi98`          | —               |
| `beta`    | `None`    | liczba: stała odwrotność temperatury bez kalibracji (ablacja: `beta = 1` to zwykły softmax) | `beta` maleje                | `_b1`            | Daghero i in.   |
| `calib`   | `"oob"`   | `"val"`: trajektorie z predykcji na zbiorze walidacyjnym zamiast urn z głosów OOB           | —                            | `_val`           | [[Opcje wspólne#calib]] |
| `bound`   | `"point"` | `"cp"`: zgodność przez jednostronną 95% granicę Cloppera-Pearsona, z zapasem na błąd próby | `"cp"`, mały zbiór kalibracji | `_cp`            | sugestia własna |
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

## W kodzie

[[softmax]] (`src/quick_inference/softmax.py`): `SoftmaxStop`, `min_beta`,
`urn_trajectories`, `change_points`, `choose_beta`, `calibrate_beta`. Testy: [[Testy#test_softmax.py — SOFTMAX]].
