---
tags: [metoda, index]
aliases: [Metody, Porównanie metod]
---

# Przegląd metod

Projekt mierzy, ile można zaoszczędzić, gdy las losowy przy predykcji **nie odpytuje
wszystkich drzew**. Każda metoda poniżej odpowiada na to samo pytanie inaczej: *kiedy
wolno przestać pytać kolejne drzewa?*

Każda notatka metody ma ten sam układ: **W skrócie → Jak działa → Parametry → Różnice
względem oryginału → Czego się spodziewać → W kodzie**.

## Metody odniesienia

| `type` | Nazwa w wynikach | Co robi | Po co |
|---|---|---|---|
| — (`sklearn_soft_voting = true`) | `rf_sklearn` | `rf.predict` ze scikit-learn: średnia prawdopodobieństw drzew (*soft voting*) | to, czego używa „normalny” użytkownik; odniesienie dla czasu (`speedup_vs_rf`, `agree_rf`) |
| `full_voting` | `full_voting` | każde drzewo daje jeden głos, wygrywa większość (*hard voting*) | dokładnie to, co przybliżają metody z wczesnym stopem; odniesienie dla `agree_full` |
| `full_averaging` | `full_averaging` | średnia wyjść wszystkich drzew (regresja) | odpowiednik `full_voting` w regresji |

> [!important] Wczesny stop przybliża *hard voting*, a nie `rf.predict`
> Soft i hard voting zwykle dają ten sam wynik, ale nie zawsze (`agree_rf` między nimi to
> ok. 0,99). Dlatego to `agree_full` mówi, czy metoda „dotrzymuje obietnicy” `pi`,
> a `agree_rf` — jak blisko jest tego, czego używa się w praktyce.

## Badane metody

| Metoda | `type` | Reguła stopu w jednym zdaniu | Liczba drzew | Dane do `fit` | Klasy | Źródło |
|---|---|---|---|---|---|---|
| [[Metoda IB pruning]] | `ib_pruning` | P(lider wygra pełne głosowanie) ≥ `pi` przy płaskim a priori | różna dla próbki | brak (tablica z pliku) | 2–3 (`multiclass = k`: dowolnie) | Hernández-Lobato i in., TPAMI 2009 |
| [[Metoda HYPER]] | `hyper` | jak IB, ale a priori składu głosów szacowane z danych | różna | `X_train` (OOB) albo `X_val` | 2–3 (`multiclass = k`: dowolnie) | Soto i in., NIPS 2016 |
| [[Metoda GLEE]] | `glee` | dolna granica przedziału ufności dla odsetka głosów lidera > 0,5 (`voting = "soft"`: ze średnich prawdopodobieństw drzew, wariant własny) | różna, min. 15 | brak | dowolnie | Basilico i in. (COMET), ICDM 2011 |
| [[Metoda MARGIN]] | `margin` | stała liczba `N*` najlepszych drzew z rankingu | **stała** | `X_train`, `y_train` (OOB) albo `X_val`, `y_val` | dowolnie | Barbareschi, Emmanuele, DSN-W 2025 |
| [[Metoda MARGIN#Wariant własny: MARGINPI|MARGINPI]] | `margin_pi` | jak MARGIN, ale `N*` to najmniejsza liczba drzew rankingu ze zgodnością z pełnym lasem ≥ `pi` na kalibracji | **stała** | jak MARGIN | dowolnie | wariant własny |
| [[Metoda MARGIN#Wariant własny: MARGINWC|MARGINWC]] | `margin_wc` | jak MARGIN, ale `N*` z pesymistycznego marginesu: decyzja ≥ `pi` próbek przetrwa dowolny podzbiór `N*` drzew (albo wzór `T(1 − μ + kσ)`) | **stała** | jak MARGIN | dowolnie | wariant własny |
| [[Metoda SOFTMAX]] | `softmax` | softmax(`beta` · głosy) daje liderowi ≥ `pi`; `beta` kalibrowana tak, by zgodność z pełnym lasem na kalibracji była ≥ `pi` (dwie klasy: stały próg przewagi) | różna dla próbki | `X_train` (OOB) albo `X_val` | dowolnie | metoda własna (reguła: Daghero i in. 2021, SPRT) |
| [[Metoda własna OWN]] | `own` | HYPER z a priori zmieszanym z jednostajnym, opcjonalnie + GLEE | różna | jak HYPER | 2–3 (`multiclass = k`: dowolnie) | metoda własna (dokument projektu) |
| [[Metody regresyjne]] | `glee_reg`, `own_reg` (`ib_reg` w [[archive|archiwum]]) | średnia pełnego lasu z ufnością `pi` nie dalej niż `delta` od bieżącej | różna | `glee_reg`: OOB do kalibracji; `own_reg`: OOB | regresja | dokument projektu |

Ustawienia wspólne dla wielu metod (kolejność drzew, reguła dla wielu klas, zbiór
kalibracyjny): [[Opcje wspólne]].

## Jak metody się od siebie różnią

**Skąd metoda wie, że może przestać.**
- *Model probabilistyczny głosów* — IB, HYPER, OWN: liczą wprost P(zgodność z pełnym lasem)
  i porównują z `pi`. Decyzja zależy tylko od liczby głosów, więc da się ją zapisać jako
  **tablicę progów** policzoną z góry.
- *Przedział ufności* — GLEE i metody regresyjne: przybliżenie normalne (albo t-Studenta)
  dla odsetka głosów / średniej. Też tablica, ale nie wymaga danych.
- *Budżet stały* — MARGIN: w ogóle nie patrzy na głosy próbki; kalibruje raz, ile drzew
  wystarczy średnio (MARGINPI: ile wystarczy do zgodności `pi`, MARGINWC: z najgorszego
  przypadku).
- *Kalibrowany próg* — SOFTMAX: reguła zależy od głosów próbki (jak IB), ale jej czułość
  (`beta`) jest dobrana na danych pod zgodność `pi`, bez modelu niepewności próbki.

**Ile wiedzy z danych.** IB i GLEE nie używają danych (tylko `T` i `pi`). HYPER i OWN
szacują z danych rozkład „jak bardzo las bywa jednomyślny”, więc stają wcześniej, ale
ich `pi` jest **średnią** po próbkach, a nie gwarancją dla każdej. MARGIN potrzebuje też
etykiet.

**Co znaczy `pi`.** Metody o tym samym `pi` dają różne gwarancje (IB: dla każdej próbki
w ramach modelu, HYPER/OWN: średnio, GLEE: w przybliżeniu normalnym, MARGIN: brak `pi`,
MARGINPI / MARGINWC / SOFTMAX: zgodność zmierzona na zbiorze kalibracyjnym).
Uczciwe porównanie to **koszt przy tej samej zgodności** (`agree_full`), patrz
[[tradeoff]] i [[Badania#Jak czytać wyniki]].

## Który wybrać

| Sytuacja | Rozsądny wybór |
|---|---|
| chcę gwarancji `pi` dla każdej próbki, 2–3 klasy | IB pruning |
| chcę jak najmniej drzew, dane zbalansowane, dużo danych uczących | HYPER |
| kompromis HYPER ↔ IB, mało danych albo klasa rzadka | OWN (`lam = 0.5`, ewentualnie `prior_balance = "balanced"`) |
| dużo klas, brak danych uczących, prosta reguła | GLEE |
| dużo klas, najprostsza reguła, zgodność `pi` z kalibracji | SOFTMAX |
| sprzęt wymaga stałego czasu predykcji | MARGIN; z zadaną zgodnością: MARGINPI |
| las regresyjny | `glee_reg` (bezpieczny), `own_reg` (mniej drzew, gwarancja średnia) |
