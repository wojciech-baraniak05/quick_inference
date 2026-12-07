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

| Parametr  | Domyślnie    | Co zmienia                                                                                                      | Więcej drzew, gdy…                             | Przyrostek nazwy  | Źródło                                         |
| --------- | ------------ | --------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- | ----------------- | ---------------------------------------------- |
| `k`       | `0.0`        | przesunięcie `N*` o `k` odchyleń marginesu                                                                      | `k` rośnie (`k < 0`: mniej drzew)              | `_k0`, `_k-0.5`   | artykuł                                        |
| `ranking` | `"mean_d_m"` | kolejność drzew: `"mean_d_m"` (MeanD-M), `"accuracy"` (trafność pojedynczego drzewa), `"none"` (kolejność lasu) | — (wpływa na jakość i zgodność, nie na `N*`)   | `_acc`, `_norank` | artykuł (`mean_d_m`), kod (`accuracy`, `none`) |
| `n_calib` | `20000`      | ile próbek użyć do kalibracji; `None` = wszystkie                                                               | —                                              | —                 | kod                                            |
| `calib`   | `"oob"`      | `"val"`: kalibracja na zbiorze walidacyjnym, bliżej artykułu                                                    | — (margines liczony z `T` głosów zamiast ~37%) | `_val`            | dokument projektu, [[Opcje wspólne#calib]]     |
| `name`    | auto         | własna nazwa                                                                                                    | —                                              | —                 | kod                                            |

Metoda nie ma `order` ani `seed`: kolejność wyznacza ranking.

```toml
[[methods]]
type = "margin"
k = 0.0                   # MARGIN_k0
# ranking = "none"        # MARGIN_k0_norank: kolejność lasu, większa zgodność z full_voting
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
  z innymi przy tej samej zgodności ([[tradeoff]]) albo użyj wariantu
  [[#Wariant własny: MARGINPI|MARGINPI]].
- `fit` trwa poniżej sekundy, działa dla dowolnej liczby klas.

## Wariant własny: MARGINPI

**Sugestia własna, nie z artykułu** (`type = "margin_pi"`, nazwa `MARGINPI_pi98`).

**Dlaczego.** Artykuł nie wyprowadza wzoru `N* = T (mu + k sigma)`; piszą tylko, że
statystyki marginesu „wprost szacują” potrzebną liczbę drzew. Wzór ma przy tym zły kierunek:
przewaga `N·M` głosów pozwala stracić ok. `N·M` drzew bez zmiany wyniku, więc większy
margines powinien dawać **mniej** drzew, a daje więcej. Skutek: na łatwych zbiorach prawie
cały las, na trudnych za mało drzew. `k = 0` nie odpowiada żadnemu poziomowi zgodności.

Przy stałym `N*` krzywa zgodność–liczba drzew zależy tylko od rankingu, a wzór wybiera
jedynie punkt na niej. MARGINPI wybiera ten punkt wprost.

**Jak działa.** Ranking jak w MARGIN. Na zbiorze kalibracyjnym (OOB albo walidacyjnym)
liczona jest zgodność głosowania `n` pierwszych drzew rankingu z głosowaniem wszystkich,
dla `n = 1..T`. `N*` to najmniejsze `n`, od którego ta zgodność jest `≥ pi` dla każdej
większej liczby drzew. Predykcja jak w MARGIN: zawsze `N*` pierwszych drzew.

| Parametr  | Domyślnie    | Co zmienia                                          | Przyrostek nazwy  |
| --------- | ------------ | --------------------------------------------------- | ----------------- |
| `pi`      | `0.98`       | docelowa zgodność z pełnym lasem na kalibracji      | `_pi98`           |
| `ranking` | `"mean_d_m"` | jak w MARGIN; `"none"` celuje wprost w `agree_full` | `_acc`, `_norank` |
| `n_calib` | `20000`      | jak w MARGIN                                        | —                 |
| `calib`   | `"oob"`      | jak w MARGIN                                        | `_val`            |

`set_pi(pi)` zmienia `pi` po `fit` bez ponownej kalibracji.

```toml
[[methods]]
type = "margin_pi"
pi = 0.98                 # MARGINPI_pi98
# ranking = "none"        # MARGINPI_pi98_norank
# calib = "val"           # MARGINPI_pi98_val
```

**Czego się spodziewać** (sprawdzenie na `make_classification`, 201 drzew, 2 seedy):

| Zbiór | `MARGIN_k0`: `N*` / zgodność | `MARGINPI_pi98`: `N*` / zgodność |
|---|---|---|
| łatwy, 2 klasy | 178–185 / 0,998–0,999 | 11–17 / 0,986–0,993 |
| trudny, 2 klasy | 114–119 / 0,980–0,985 | 138–145 / 0,985–0,986 |
| trudny, 4 klasy | 92–97 / 0,960–0,968 | 178–183 / 0,989–0,991 |

- Na łatwych zbiorach kilkanaście razy mniej drzew, na trudnych więcej, ale zgodność
  trzyma `pi`.
- Kalibracja OOB jest zwykle zachowawcza: na próbkę uczącą głosuje ok. 37% drzew, a mniej
  głosów to mniej stabilne głosowanie, więc `N*` wychodzi większe niż trzeba.
- `pi` jest spełnione na zbiorze kalibracyjnym, bez zapasu na błąd próby. Przy
  `calib = "val"` i małym zbiorze walidacyjnym zgodność na teście bywa nieco poniżej `pi`
  (0,974–0,983 przy 1400 próbkach walidacyjnych).
- Szczegóły: [[margin#Wariant MarginPi|margin: Wariant MarginPi]].

## Wariant własny: MARGINWC

**Sugestia własna, nie z artykułu** (`type = "margin_wc"`, nazwy `MARGINWC_pi98`,
`MARGINWC_k2_norm`).

**Skąd.** Przy przewadze `L = T·M` głosów usunięcie `T − n` drzew w najgorszym razie
(wszystkie głosowały na lidera) daje przewagę `T·M − (T − n)`, więc decyzja przetrwa
**dowolny** podzbiór `n > T(1 − M)` drzew. Mały margines → dużo drzew (kierunek odwrotny
niż we wzorze artykułu). Jedno `N*` dla wszystkich próbek wyznaczają próbki o małym
marginesie, więc zamiast średniej bierze się margines pesymistyczny.

**Dwie reguły** (`rule`):

| `rule`                  | `N*`                                                | Margines                                             | Poziom                                                                                   |
| ----------------------- | --------------------------------------------------- | ---------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `"quantile"` (domyślna) | kwantyl rzędu `pi` z potrzebnych liczb drzew próbek | lider – druga klasa, wszystkie próbki                | `pi` (≥ `pi` próbek kalibracyjnych zachowuje decyzję dla dowolnego podzbioru `N*` drzew) |
| `"normal"`              | `⌈T(1 − μ + kσ)⌉`                                   | jak w MARGIN: klasa prawdziwa, tylko poprawne próbki | `k` (bez `pi`)                                                                           |

| Parametr | Domyślnie | Przyrostek nazwy |
|---|---|---|
| `rule` | `"quantile"` | `"normal"`: `_norm` |
| `pi` | `0.98` (tylko `quantile`) | `_pi98` |
| `k` | `2.0` (tylko `normal`) | `_k2` |
| `ranking`, `n_calib`, `calib` | jak w MARGIN | `_acc` / `_norank`, `_val` |

```toml
[[methods]]
type = "margin_wc"
pi = 0.98                 # MARGINWC_pi98
# rule = "normal"         # MARGINWC_k2_norm (wtedy k zamiast pi)
# k = 2.0
```

**Czego się spodziewać** (to samo sprawdzenie co dla MARGINPI: 201 drzew, 2 seedy, OOB
i val):

| Zbiór | `MARGINPI_pi98` | `MARGINWC_pi98` | `MARGINWC_k2_norm` |
|---|---|---|---|
| łatwy, 2 klasy | 3–17 drzew / 0,983–0,993 | 139–178 / 0,997–0,998 | 75–105 / 0,994–0,998 |
| trudny, 2 klasy | 97–145 / 0,976–0,986 | 197–199 / 0,997–0,998 | 185–190 / 0,994–0,996 |
| trudny, 4 klasy | 156–183 / 0,974–0,991 | 198–201 / 0,990–1,000 | 201 / 1,000 |

- **Gwarancja z najgorszego przypadku jest bardzo zachowawcza.** Próbki przy granicy mają
  przewagę bliską 0, więc potrzebują prawie całego lasu; gdy jest ich więcej niż `1 − pi`,
  `N*` dochodzi do `T`. W rzeczywistości usunięte drzewa głosują mniej więcej
  proporcjonalnie, a nie wszystkie przeciw liderowi, więc MARGINPI (zgodność mierzona)
  stoi wcześniej.
- Przy `calib = "val"` zawsze `N*` MARGINWC ≥ `N*` MARGINPI przy tym samym `pi`.
- Rola w porównaniu: zachowawcza granica górna z gwarancją niezależną od rankingu,
  a `rule = "normal"` pokazuje, jak wypada dosłowny wzór z pesymistycznym marginesem.
- `rule = "normal"` to **wariant MARGIN z poprawionym wzorem** (`T(1 − μ + kσ)` zamiast
  `T(μ + kσ)`, te same `μ`, `σ` i ranking); wzór z artykułu zostaje jako `type = "margin"`,
  więc oba stoją obok siebie w configach (`MARGIN_k0`, `MARGINWC_k2_norm`).
- Szczegóły: [[margin#Wariant MarginWorstCase|margin: Wariant MarginWorstCase]].

## W kodzie

- [[calib_data]] — `calibration_set`, `oob_calibration_set`, `votes_from_predictions`
- [[margin]] — `vote_margin`, `margin_stats`,
  `n_trees_from_margin`, `margin_drop`, `rank_trees`, `agreement_curve`,
  `n_trees_for_agreement`, `trees_needed`, `n_trees_for_quantile`, `RankedVoting`,
  `MarginEarlyStop`, `MarginPi`, `MarginWorstCase`
- [[base#FixedVoting]] — głosowanie stałej listy drzew
