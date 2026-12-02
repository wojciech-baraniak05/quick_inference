---
tags: [badania, analiza]
aliases: [Eksperymenty, Jak prowadzić badania]
---

# Jak prowadzić badania

## Typowe eksperymenty

| Pytanie | Co zmienić w `config.toml` ([[Konfiguracja]]) |
|---|---|
| wpływ poziomu ufności | kilka bloków tej samej metody z różnym `pi` (0,9 / 0,95 / 0,98 / 0,99); dla IB najpierw wygeneruj tablice |
| wpływ rozmiaru lasu | `forest.n_trees` (+ tablice IB dla nowego `T`); wyniki trafiają do tego samego pliku (kolumna `n_trees`) |
| wpływ głębokości drzew | `forest.max_depth` (np. 5, 10, `"none"`); dla jednego zbioru `[forest.per_dataset.<zbiór>]` |
| zbiory wieloklasowe | `datasets = ["generated/multiclass/…"]`; dla 4+ klas `multiclass = 2` (albo `3`) |
| duże / rzeczywiste dane | `datasets = ["real_data/binary"]`; uwaga na rozmiar SUSY ([[Ograniczenia]]) |
| rzetelne czasy | `n_repeats = 3–5`, większe `n_online` |
| out-of-bag a zbiór walidacyjny | `val_size = 0.1` i bloki `hyper` / `own` / `margin` / `margin_pi` / `margin_wc` bez `calib` i z `calib = "val"` |
| koszt przy tej samej zgodności | kilka bloków każdej metody z różnym `pi` (MARGIN: różnym `k`) |
| wpływ parametrów metod (przy `pi = 0.98`) i kolejności drzew | gotowe `configs/{binary,multiclass,regression}_config_params.toml`, każdy do 30 min |

`out_file` nie trzeba zmieniać przy nowym eksperymencie: ustawienia przebiegu są kolumnami
pliku, więc przebiegi z innym `n_trees`, `max_depth` czy `val_size` dopisują się obok.
Zastępowany jest tylko wiersz z tymi samymi ustawieniami, scenariuszem i metodą (np. po
poprawce w kodzie). Osobny plik przydaje się, gdy chcesz zachować oba wyniki takiego
powtórzenia.

## Uruchomienie i podsumowanie

```powershell
cd src
python testing.py                                   # albo: python testing.py ../configs/binary_config_full.toml
cd ..
python analysis/summary.py                          # domyślnie out_file z configu
python analysis/summary.py data/results/regression.parquet 0.98 0.99   # + koszt przy tych agree_full
```

`summary.py` ([[summary]]) wypisuje średnie metryk po seedach dla każdego zbioru i metody,
osobno dla `batch` i `online`, a na końcu przebiegi z `agree_full < pi`. Ustawienia, które
w pliku się zmieniają (np. dwa `max_depth`), stają się dodatkowymi poziomami tabeli, więc
nie są uśredniane razem.

## Jak czytać wyniki

- **Zgodność.** Dla IB `agree_full` powinno być ≥ `pi`, zwykle jest *znacznie* wyższe
  (np. 0,997 przy `pi = 0.98`): `pi` to minimalne prawdopodobieństwo zgodności w chwili
  stopu, a większość próbek jest daleko od granicy decyzyjnej. HYPER i OWN dają zgodność
  bliską `pi` (gwarancja średnia). MARGIN nie ma `pi` — jego `agree_full` zależy od `k`;
  MARGINPI i MARGINWC mają `pi` (zgodność na zbiorze kalibracyjnym, MARGINWC bardzo
  zachowawczo, [[Metoda MARGIN#Wariant własny: MARGINWC]]).
- **Porównuj przy tej samej zgodności, nie przy tym samym `pi`.** Metody o tym samym `pi`
  dają różne gwarancje ([[Przegląd metod#Jak metody się od siebie różnią]]). [[tradeoff]]
  z kilku `pi` / `k` jednej rodziny buduje krzywą (zgodność, koszt) i odczytuje koszt
  (`trees_frac`, `ms_per_sample`) potrzebny do zadanej zgodności.
- **Klasa rzadka.** `agree_full` bliskie 1 nie wyklucza, że metoda gubi predykcje klasy
  rzadkiej — patrz `agree_full_minclass` ([[Metoda HYPER#Czego się spodziewać]]).
- **Jakość.** `accuracy` metod z wczesnym stopem jest bardzo blisko `full_voting`; różnica
  względem `rf_sklearn` wynika głównie z soft vs hard voting, a nie z przycinania.
- **Oszczędność pracy.** `trees_frac` to zysk niezależny od implementacji — najlepszy do
  porównań między metodami.
- **Oszczędność czasu.** `speedup_vs_*` zależy od trybu (niżej).

## Batch a online

Przykład z `binary_check` / `hard_nonlinear` (501 drzew, `max_depth = 5`, `pi = 0.98`, IB):

| | `trees_frac` | `speedup_vs_full` online | `speedup_vs_full` batch |
|---|---|---|---|
| binary_check | 0,043 | **23,8×** | 6,1× |
| hard_nonlinear | 0,065–0,072 | **17,3×** | 2,4× |

- **Online** (jedna próbka na raz): koszt to praktycznie liczba odpytanych drzew × stały
  koszt wywołania, więc czas spada prawie proporcjonalnie do `trees_frac`. To scenariusz,
  dla którego wczesny stop jest najbardziej naturalny (serwowanie modelu na żądanie).
- **Batch** (cały zbiór naraz): każde drzewo trzeba wywołać, dopóki *jakakolwiek* próbka
  jest aktywna; zysk bierze się z tego, że kolejne drzewa dostają coraz mniej próbek.
  Narzut wywołań i rzadkie trudne próbki (`trees_max = 501`) ograniczają przyspieszenie.

Liczby w tabeli są sprzed `FastTree` ([[base#FastTree]]): wtedy każde `tree.predict`
płaciło ok. 0,07–0,1 ms za walidację wejścia. Proporcje `speedup_vs_full` są podobne, ale
`speedup_vs_rf` jest teraz wyraźnie wyższe — `rf.predict` dla jednej próbki kosztuje
kilkanaście ms (walidacja + joblib), wielokrotnie więcej niż własna pętla po drzewach.
Dlatego przyspieszenie podajemy względem obu odniesień. Od 2026-12-02 `rf_sklearn` liczy
ten sam soft voting na `FastTree` ([[voting#SklearnRF]]), więc w nowych wynikach
`speedup_vs_rf` nie zawiera już narzutu wywołania scikit-learn.

## Analiza interaktywna

Wyniki są w pliku, a nie w obiektach `testing.py`, więc analiza zaczyna się od jego
wczytania. Z katalogu głównego:

```python
import sys
sys.path.insert(0, "analysis")
import numpy as np, pandas as pd
from metrics import compute_metrics          # analysis/paths.py dokłada src do sys.path
from summary import aggregate, summary

f = "data/results/binary.parquet"
raw = pd.read_parquet(f)
m = compute_metrics(raw)                            # te same wiersze, tablice → metryki
summary(m)                                          # to samo, co python analysis/summary.py
aggregate(m, by=["dataset"], mode="batch")          # mean/std po seedach
aggregate(m, by=[], mode="online", stats="mean")    # wiersz na metodę

# część pliku: kolumny i wiersze wybrane przy czytaniu
pd.read_parquet(f, columns=["dataset", "seed", "method", "time_s"],
                filters=[("mode", "==", "batch"), ("dataset", "==", "imbalanced")])

# dane per próbka: rozkład liczby drzew IB na jednym zbiorze, wszystkie seedy
r = raw.query("mode == 'batch' and method == 'IB_pi98' and dataset == 'binary_small'")
np.bincount(np.concatenate(r["n_used"].to_numpy()))
```

`compute_metrics` potrzebuje kolumn `method`, `mode`, `time_s`, `T`, `task` i tablic
(w regresji też `delta`). Przebiegi rozpoznaje po pozostałych kolumnach, więc można mu dać
tabelę zawężoną do części zbiorów, seedów lub scenariuszy. **Metody filtruj dopiero
w wyniku**: bez wiersza `full_voting` pozostałe metody tracą `agree_full`
i `speedup_vs_full`. Dla 100 przebiegów po 7 metod liczy ok. 3 s. Czasy metod policzonych
w różnych uruchomieniach (różne `date`) porównuj ostrożnie.

## Pełna analiza i raport

- [[binary]] (`python analysis/binary.py`, komórki `# %%`): klasyfikacja binarna — jakość
  (accuracy, balanced accuracy, precision/recall/F1 klasy rzadkiej, macro F1, MCC), koszt
  (drzewa na próbkę, też per klasa), zgodność z `full_voting` (ogólna, zbalansowana, na
  klasie rzadkiej), szybkość i testy równoważności (dwumianowy `agree ≥ pi`, McNemar,
  TOST ±0,5 pp, Friedman + Nemenyi, Wilcoxon). Domyślnie czyta szybki plik
  `binary_test.parquet` budowany z `classification_all.parquet`.
- [[report]]: porównanie z dokumentu wymagań (WF-05–WF-07, [[Wymagania]]) dla
  klasyfikacji binarnej, wieloklasowej i regresji naraz; tabele (CSV, Markdown, LaTeX)
  i `report.md` z diagramami różnic krytycznych w `data/results/report/`:

  ```powershell
  python analysis/report.py data/results/classification_all.parquet data/results/regression.parquet --target 0.98
  ```

  Z `--target` progi każdej rodziny metod są najpierw kalibrowane do tej zgodności na
  części walidacyjnej zbioru testowego (`--val-frac`).
