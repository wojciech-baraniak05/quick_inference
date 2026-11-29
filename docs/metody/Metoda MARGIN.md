---
tags: [metoda, klasyfikacja]
aliases: [MARGIN, MARGIN_k0, margin]
źródło: "Barbareschi, Emmanuele, A Margin Based Early-Stopping Approach for Random Forest Classifiers, DSN-W 2025"
---

# MARGIN (ranking drzew i liczba drzew z marginesu)

## W skrócie

Jedyna badana metoda, w której **każda próbka dostaje tę samą liczbę drzew**. Offline,
na danych z etykietami, drzewa są ustawiane od najważniejszego, a z typowego marginesu
lasu wyliczana jest liczba `N*`. Po wdrożeniu głosuje zawsze `N*` pierwszych drzew
rankingu. Nie ma poziomu ufności `pi`; kompromis ustawia `k`.

## Jak działa

**Margines** próbki mówi, jak pewne jest głosowanie:

```
M = (v_c − v_c*) / N
```

`v_c` — głosy klasy prawdziwej, `v_c*` — głosy najlepszej innej klasy, `N` — liczba
głosujących drzew. `M > 0` to poprawna klasyfikacja, `M` bliskie 1 to prawie jednogłośny las.

**Faza offline (`fit`).**
1. **Zbiór kalibracyjny**: `n_calib` próbek uczących oceniane out-of-bag (albo zbiór
   walidacyjny przy `calib = "val"`).
2. **Ranking drzew** (`ranking`). Domyślnie MeanD-M: ocena drzewa to średni spadek
   marginesu próbek po usunięciu tego jednego drzewa z zespołu; drzewa o największym
   spadku idą pierwsze.
3. **Liczba drzew**: średnia `mu` i odchylenie `sigma` marginesu próbek **poprawnie
   sklasyfikowanych**, a z nich

   ```
   N* = ⌈T · (mu + k · sigma)⌉,   obcięte do [1, T]
   ```

**Predykcja.** Głosowanie większościowe `N*` pierwszych drzew rankingu — bez sprawdzania
stopu, więc czas jest stały i przewidywalny (`trees_mean = trees_median = trees_max = N*`).

## Parametry

| Parametr  | Domyślnie    | Co zmienia                                                                                                      | Więcej drzew, gdy…                             | Przyrostek nazwy | Źródło                                         |
| --------- | ------------ | --------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- | ---------------- | ---------------------------------------------- |
| `k`       | `0.0`        | przesunięcie `N*` o `k` odchyleń marginesu                                                                      | `k` rośnie (`k < 0`: mniej drzew)              | `_k0`, `_k-0.5`  | artykuł                                        |
| `ranking` | `"mean_d_m"` | kolejność drzew: `"mean_d_m"` (MeanD-M), `"accuracy"` (trafność pojedynczego drzewa), `"none"` (kolejność lasu) | — (wpływa na jakość i zgodność, nie na `N*`)   | —                | artykuł (`mean_d_m`), kod (`accuracy`, `none`) |
| `n_calib` | `20000`      | ile próbek użyć do kalibracji; `None` = wszystkie                                                               | —                                              | —                | kod                                            |
| `calib`   | `"oob"`      | `"val"`: kalibracja na zbiorze walidacyjnym, bliżej artykułu                                                    | — (margines liczony z `T` głosów zamiast ~37%) | `_val`           | dokument projektu, [[Opcje wspólne#calib]]     |
| `name`    | auto         | własna nazwa                                                                                                    | —                                              | —                | kod                                            |

Metoda nie ma `order` ani `seed`: kolejność wyznacza ranking.

```toml
[[methods]]
type = "margin"
k = 0.0                   # MARGIN_k0
# ranking = "none"        # kolejność lasu: większa zgodność z full_voting
# calib = "val"           # MARGIN_k0_val
```

`set_k(k)` zmienia `k` po `fit` bez ponownej kalibracji (np. do krzywej koszt–zgodność
w notebooku); nazwa w wynikach się nie zmienia.

## Różnice względem oryginału

| Artykuł | Tutaj | Rodzaj | Wpływ na wyniki |
|---|---|---|---|
| zbiór kalibracyjny = połowa zbioru testowego | dane uczące oceniane out-of-bag; cały zbiór testowy zostaje do pomiaru, jak dla innych metod; `calib = "val"` — zbiór walidacyjny odłożony z danych uczących | zmiana | margines dzielony przez liczbę drzew, które głosowały (ok. 37% lasu), a nie przez `N`; las musi mieć `bootstrap=True` |
| zaokrąglenie `N*` nieopisane | w górę (zachowawczo), w `[1, T]` | uzupełnienie luki | najwyżej jedno drzewo więcej |
| MeanD-M „dla każdego drzewa średni spadek marginesu” | jedna ocena na drzewo względem pełnego lasu, średnia po próbkach, na które drzewo głosuje; wariant iteracyjny (ponowna ocena po każdym usunięciu) nie jest zaimplementowany | interpretacja | — |
| rankingi: podobieństwo, trafność, margines | `mean_d_m`, `accuracy`, `none`; ranking oparty na podobieństwie nie jest opisany w artykule i go nie ma | zakres | — |
| „poprawnie sklasyfikowana” | `argmax` głosów (jak `full_voting`) = klasa prawdziwa | uzupełnienie luki | — |
| strojenie `k` na urządzeniu wg obserwowanej trafności | tylko `set_k`; algorytmu strojenia artykuł nie podaje, więc go nie ma | zakres | — |

## Czego się spodziewać

- **Więcej drzew na łatwych zbiorach.** `N*` rośnie ze średnim marginesem: przy `k = 0`
  i 501 drzewach to ok. 310–350 drzew na sprawdzonych zbiorach binarnych, wielokrotnie
  więcej niż IB przy zbliżonym `agree_full`.
- Ranking `mean_d_m` wybiera drzewa najlepiej wspierające klasę prawdziwą: podzespół bywa
  **trafniejszy** od pełnego lasu, ale przez to **mniej zgodny** z `full_voting` niż tyle
  samo drzew w kolejności lasu (`ranking = "none"`).
- Brak `pi`: końcowa kontrola `agree_full ≥ pi` tej metody nie obejmuje; porównuj ją
  z innymi przy tej samej zgodności ([[tradeoff]]).
- `fit` trwa poniżej sekundy, działa dla dowolnej liczby klas.

## W kodzie

- [[margin]] — `calibration_predictions`, `vote_margin`, `margin_stats`,
  `n_trees_from_margin`, `margin_drop`, `rank_trees`, `MarginEarlyStop`
- [[base#FixedVoting]] — głosowanie stałej listy drzew
