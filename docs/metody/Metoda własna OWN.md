---
tags: [metoda, klasyfikacja, własna]
aliases: [OWN, own, OWN_lam0.5_pi98, Metoda własna]
źródło: "dokument projektu (Projekt zespołowy: laboratorium 2), wzór (9)"
---

# OWN (metoda własna dla klasyfikacji)

## W skrócie

[[Metoda HYPER|HYPER]], w którym a priori z danych jest **zmieszane z jednostajnym**
a priori [[Metoda IB pruning|IB pruning]]. `lam` przesuwa metodę płynnie od IB (ostrożny,
bez danych) do HYPER (szybki, ale wrażliwy na złe oszacowanie a priori). Opcjonalnie
dokłada regułę [[Metoda GLEE|GLEE]]: głosowanie kończy się, gdy pozwala na to którakolwiek
z dwóch reguł.

## Jak działa

**Na czym bazuje.** Zaletą HYPER jest a priori z danych, słabością — że to tylko
oszacowanie (mały zbiór, inne dane testowe niż uczące, klasa rzadka). Mieszanka z rozkładem
jednostajnym sprawia, że **żaden układ głosów nie ma zerowego prawdopodobieństwa a priori**,
więc metoda nie „wierzy” danym bezwarunkowo.

```
P(T) = lam · P_OOB(T) + (1 − lam) · P_jednostajny(T)
```

**Krok po kroku (`fit`).**
1. A priori `P_OOB` dokładnie jak w HYPER (głosy OOB albo walidacyjne, skalowanie do `T`,
   wygładzanie, opcjonalnie `prior_balance`).
2. Zmieszanie z jednostajnym (`lam`).
3. Tablica progów HYPER-a z tego a priori.
4. Przy `glee = true` dodatkowo tablica GLEE z poziomem `pi_glee` i minimum `min_votes`.

**Predykcja.** Jak w HYPER; przy `glee = true` stop, gdy
`stop_HYPER(t)` **lub** (`stop_GLEE(t)` i odpytano ≥ minimum drzew).

| `lam` | Zachowanie |
|---|---|
| `1` | HYPER (identyczna tablica) |
| `0` | IB pruning (ta sama tablica we wszystkich osiągalnych komórkach) |
| pośrednie | kompromis: mniej drzew niż IB, większa zgodność niż HYPER |

## Parametry

| Parametr | Domyślnie | Co zmienia | Więcej drzew, gdy… | Przyrostek nazwy | Źródło |
|---|---|---|---|---|---|
| `pi` | `0.99` | poziom reguły HYPER | `pi` rośnie | `_pi98` | jak HYPER |
| `lam` | `0.5` | waga a priori z danych w mieszance | `lam` maleje (bliżej IB) | `_lam0.5` | dokument projektu |
| `glee` | `false` | dokłada regułę GLEE (stop, gdy którakolwiek pozwala) | `false` | `_glee` | dokument projektu |
| `pi_glee` | `None` (= `pi`) | osobny poziom reguły GLEE | `pi_glee` rośnie | — | kod |
| `min_votes` | `None` (jak w GLEE: 15 / 30 / 45; `exact`: 1) | minimum drzew dla reguły GLEE (nie dotyczy reguły HYPER) | rośnie | — | jak GLEE |
| `interval` | `"wald"` | przedział reguły GLEE (`"exact"`: Clopper-Pearson) | — | `_glee_cp` | **sugestia własna** (`exact`) |
| `n_prior`, `smooth`, `smooth_mode`, `prior_balance` | jak w HYPER | a priori z danych | jak w HYPER | `_mass`, `_bal` | [[Metoda HYPER#Parametry]] |
| `multiclass` | `"full"` | `k` (`"pair"` = 2): a priori dla lidera i `k − 1` rywali, dowolna liczba klas | — | `_top{k}` | [[Opcje wspólne#multiclass]] |
| `rivals` | `"anonymous"` | `"identified"`: a priori dla każdego podzbioru `k` klas; liczy się długo | — | `_id` | [[Opcje wspólne#rivals (HYPER, OWN)]] |
| `calib` | `"oob"` | `"val"`: a priori ze zbioru walidacyjnego | — | `_val` | [[Opcje wspólne#calib]] |
| `order`, `seed` | `"fixed"`, `None` | kolejność drzew | — | `_shuf`, `_rand` | [[Opcje wspólne#order]] |
| `name` | auto | własna nazwa | — | — | kod |

```toml
[[methods]]
type = "own"
pi = 0.98
lam = 0.5                    # OWN_lam0.5_pi98
# glee = true                # OWN_lam0.5_pi98_glee
# prior_balance = "balanced" # OWN_lam0.5_pi98_bal
```

## Co dodaje względem metod, z których powstała

To metoda własna, więc zamiast „różnic względem artykułu” — co jest wzięte, a co nowe:

| Element | Skąd | Uwagi |
|---|---|---|
| model urny, tablica progów, osobne tablice dla klas prowadzących, pętla predykcji | HYPER | bez zmian; te same wymagania (`X_train`, `bootstrap=True`) |
| mieszanie a priori z jednostajnym (`lam`) | **nowe** (wzór (9) dokumentu projektu) | `lam = 1` → HYPER, `lam = 0` → IB |
| reguła GLEE obok reguły HYPER | **nowe** (wariant rozszerzony z dokumentu) | wcześniej tablice były łączone w jedną (`merge_glee`); teraz GLEE sprawdzane osobno, z minimum na wszystkich odpytanych drzewach, jak w `Glee` |
| `prior_balance` | sugestia własna (z HYPER) | mieszanie dotyczy a priori już zważonego |
| strojenie `lam` na zbiorze walidacyjnym | — | nie zaimplementowane |

## Czego się spodziewać

- Próbny przebieg (5000 próbek, 2 klasy, 501 drzew, `pi = 0.98`, 2 seedy): OWN z
  `lam = 0.5` — 17,7 drzewa przy `agree_full` 0,994; HYPER 14,5 przy 0,981; IB 19,0 przy
  0,996. Jeden mały zbiór, nie wynik badania.
- **Klasa rzadka.** W OWN `prior_balance = "balanced"` usuwa stratę klasy rzadkiej
  (0,062 / 0,053 → 0 / 0,002) **bez** wzrostu ogólnej niezgodności — inaczej niż w HYPER.
- **`glee = true`**: dwie reguły to więcej okazji do błędu, więc porównuj warianty przy
  tym samym `agree_full`, a nie przy tym samym `pi`. Liczba drzew na próbkę to minimum
  z liczby drzew OWN bez GLEE i GLEE.
- Limit klas jak w HYPER (`full`: 2–3 klasy przy 501 drzewach).

## W kodzie

- [[own]] — `Own` (nadpisuje `_adjust_prior`, a dla reguły GLEE `_fit`, `_stop_batch`,
  `_stop_one`)
- [[hyper#uniform_prior]], [[hyper#Hyper]] — reszta mechaniki
- [[glee#glee_table]] — reguła GLEE
