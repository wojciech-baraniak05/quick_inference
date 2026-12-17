---
tags: [moduł, analysis2]
źródło: analysis2/common/
aliases: [analysis2 common]
---

# common — `analysis2/common/`

Wspólna część trzech analiz: [[binary_analysis]], [[multiclass_analysis]]
i [[regression_analysis]]. Nie zależy od zadania: różnice opisuje `data.Setup`. Nie importuje
niczego z `analysis/`.

| Plik | Rola |
|---|---|
| `data.py` | `Setup` (pełny las, metody, metryki, testy), opis zbiorów, liczniki las po lesie z cache, wybór metod, czasy predykcji |
| `stats.py` | Holm, przedział t Nadeau–Bengio, BCa, przedział t, CD Nemenyiego, korelacja rangowo-dwuseryjna |
| `tables.py` | T2, Friedman i CD, Wilcoxon, W/T/L, S4, T6, kontrole poprawności |
| `output.py` | zapis CSV w czytelnych jednostkach: `[%]`, `[pp]`, 2 miejsca (ΔR²: 4), p-wartości bez zaokrąglania |
| `pipeline.py` | kolejność kroków i argumenty analizy wieloklasowej i regresji |
| `plots.py` | tabele i wykresy ich notatników `view.py` |

Analiza binarna ma własny `__main__.py` i `view.py`, ale te same testy i tabele.

## Setup

| Pole | Znaczenie |
|---|---|
| `full` | pełny las: `full_voting` albo `full_averaging` |
| `methods`, `proposed` | warianty w kolejności tabel i metoda własna (odniesienie testów par) |
| `metrics`, `bounded` | kolumny T2 i te z nich, które dostają przedział BCa (reszta: Nadeau–Bengio) |
| `quality` | różnica jakości z pełnym lasem: `d_acc` albo `d_r2` |
| `tests` | metryki testów i czy większa jest lepsza |
| `distance` | metryka, w której pełny las ma zawsze 0, więc nie bierze udziału w rangach |

## Wybór lasów i metod

`selected` bierze tylko lasy z podaną liczbą drzew (`--trees`), uczone na całej części uczącej
(`train_set = "train"`). Plik może więc zawierać też inne lasy. Metoda z `METHODS` bez wyników
na którymś zbiorze kończy analizę błędem, bo test Friedmana wymaga pełnej tabeli
zbiór × metoda. `00_methods.csv` pokazuje, na ilu zbiorach jest każda metoda pliku.

Cache liczników (`<out>/cache/<nazwa pliku wyników>.parquet`) obejmuje wszystkie lasy i metody,
więc zmiana `METHODS` albo `--trees` nie wymaga `--rebuild`.

Gdy pliku zbioru nie ma na dysku, `n` pochodzi z pliku wyników, a `p` (liczba cech) jest puste.
