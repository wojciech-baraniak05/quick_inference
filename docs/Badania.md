---
tags: [badania, analiza]
aliases: [Eksperymenty, Jak prowadzić badania]
---

# Jak prowadzić badania

## Typowe eksperymenty

| Pytanie | Co zmienić w `config.toml` ([[Konfiguracja]]) |
|---|---|
| wpływ poziomu ufności | kilka bloków tej samej metody z różnym `pi` (0,9 / 0,95 / 0,98 / 0,99); dla IB najpierw wygeneruj tablice |
| wpływ rozmiaru lasu | `forest.n_trees` (+ tablice IB dla nowego `T`); wyniki trafiają do tego samego pliku (kolumna `T`) |
| wpływ głębokości drzew | `forest.max_depth` (np. 5, 10, `"none"`); dla jednego zbioru `[forest.per_dataset.<zbiór>]` |
| zbiory wieloklasowe | `datasets = ["generated/multiclass/…"]`; dla 4+ klas `multiclass = 2` (albo `3`) |
| rzeczywiste dane | `datasets = ["real_data/binary"]` (11 zbiorów z UCI, do 100 000 wierszy, [[Zbiory danych]]) |
| rzetelne czasy | `n_repeats = 3–5`, większe `n_online` |
| out-of-bag a zbiór walidacyjny | `val_size = 0.1` i bloki `hyper` / `own` / `margin` / `margin_pi` / `margin_wc` bez `calib` i z `calib = "val"` |
| koszt przy tej samej zgodności | kilka bloków każdej metody z różnym `pi` (MARGIN: różnym `k`) |
| wpływ wag klas lasu | `class_weight = ["none", "balanced"]` w `[forest.per_dataset.<zbiór>]`: dwa lasy na tym samym podziale, porównanie w parach (tabela `class_weight_variants` w [[report]]) |
| wpływ parametrów metod, kolejności drzew, `pi` (zgodność, drzewa, jakość) | gotowe `configs/agreement/<zadanie>/all.toml` (protokół niżej): wszystkie warianty metod naraz |
| czas | `configs/time/<zadanie>/` (protokół niżej); na razie `binary/real.toml` |

`out_file` nie trzeba zmieniać przy nowym eksperymencie: ustawienia przebiegu są kolumnami
pliku, więc przebiegi z innym `n_trees` (kolumna `T`), `max_depth` czy `val_size` dopisują się obok.
Zastępowany jest tylko wiersz z tymi samymi ustawieniami, scenariuszem i metodą (np. po
poprawce w kodzie). Osobny plik przydaje się, gdy chcesz zachować oba wyniki takiego
powtórzenia.

## Uruchomienie i podsumowanie

```powershell
python -m benchmark          # albo: ... configs/agreement/binary/all.toml
python -m analysis.summary   # domyślnie out_file z configu
python -m analysis.summary data/results/regression.parquet 0.98 0.99   # + koszt przy tych agree_full
```

`summary.py` ([[summary]]) wypisuje średnie metryk po przebiegach (seedy × foldy) dla
każdego zbioru i metody,
osobno dla `batch` i `online`, a na końcu przebiegi z `agree_full < pi`. Ustawienia, które
w pliku się zmieniają (np. dwa `max_depth`), stają się dodatkowymi poziomami tabeli, więc
nie są uśredniane razem.

## Protokół końcowych przebiegów

Badanie ma dwa cele z osobnymi configami
([[Decyzje projektowe#Cele: zgodność i czas]]):

**Zgodność** — `configs/agreement/{binary,multiclass,regression}/all.toml`, pliki
`data/results/agreement/<zadanie>.parquet`:

- **5 × 5 stratyfikowana walidacja krzyżowa** (`seeds = [1, 2, 3, 4, 5]`, `folds = 5`):
  każda próbka jest w teście dokładnie raz na seed, więc testy na poziomie próbek (McNemar,
  gwarancja `pi`) są liczone per przejście bez powtórzeń próbek
  ([[Decyzje projektowe#Protokół badań: zbiory, podziały, testy]]). Pięć seedów wynika
  z wahania `agree_full` między lasami.
- **Wszystkie zbiory zadania**: syntetyczne z `generated/<zadanie>` i rzeczywiste
  z `real_data/<zadanie>` ([[Zbiory danych]]); najpierw
  `python -m data_generate.generate` i `python -m data_generate.download`. Zbiory z `generated/sanity` nie wchodzą do testów.
- **Wszystkie warianty metod** (siatka jeden czynnik naraz, w regresji mała pełna siatka,
  [[Konfiguracja#Gotowe konfiguracje]]), tylko `batch`, `n_repeats = 1`: czas nie jest mierzony, raport pomija metryki czasu.
- Trzy zadania mogą liczyć się równolegle (`python -m benchmark ...` w trzech terminalach);
  `--resume` jest tu bezpieczne, bo czasy nie są wynikiem.
- **Raport**: `python -m analysis.report` bez argumentów czyta trzy pliki
  `data/results/agreement/*.parquet` przebieg po przebiegu ([[report]]).

**Czas** — `configs/time/<zadanie>/`. Zasady pomiaru: jedna sesja dla całego
pliku, bez `--resume` i z `skip_existing = false` (czasy metod z różnych sesji nie są
porównywalne), zasilanie sieciowe, bez innego obciążenia komputera, `n_repeats >= 3`.
Pierwszy config, `configs/time/binary/real.toml`: 11 rzeczywistych zbiorów binarnych,
1 seed × 5 foldów, `batch` i `online` (`n_online = 500`), `n_repeats = 5`, `rf_sklearn`,
lasy jak w celu zgodności (501 drzew, głębokość 5). Metody przy `pi = 0.98`, kolejność
`fixed`, kalibracja out-of-bag: `IB_pi98`, `HYPER_pi98` i `_bal`, `OWN_lam{0.25,0.5,0.75}_pi98`,
`GLEE_pi98`, `MARGIN_k{-1,0,1,2}`, `MARGINWC_k{-1,0,1,2}_norm`. Wyniki
`data/results/time/binary_real.parquet`.

Regresja, `configs/time/regression/all.toml`: wszystkie 16 zbiorów zadania, ten sam protokół
(1 seed × 5 foldów, `n_online = 500`, `n_repeats = 5`) i dokładnie te same metody i lasy co
w celu zgodności. Wyniki `data/results/time/regression.parquet`.

Oczekiwana moc: przy N = 16–19 zbiorach najmniejsze możliwe p Wilcoxona (2/2ᴺ) jest mniejsze
od progu Holma także przy 65–73 porównaniach z kontrolą (0,05/73), więc test może odrzucić H0,
choć z mniejszą mocą niż przy kilku metodach. Przy mniejszej liczbie zbiorów raport wypisuje
ostrzeżenie.

## Jak czytać testy statystyczne

Wszystkie testy są w [[stat_tests]], a [[report]] i [[binary]] tylko je wywołują.
Kontrolą jest pełny zespół (`full_voting` / `full_averaging`).

| Tabela | Pytanie | Jednostka | Jak czytać |
|---|---|---|---|
| `pi_guarantee_*` | czy zgodność z pełnym lasem jest >= `pi` | przejście (zbiór, seed) | `violations`: przejścia z istotnym naruszeniem po Holmie w obrębie metody; `ci_lo`/`ci_hi`: przedział Cloppera–Pearsona zgodności łącznej |
| `mcnemar_*` | czy metoda myli się inaczej niż pełny las | przejście | `reject_all`: zbiory, na których H0 odrzucono w każdym powtórzeniu; `full_better_all`: z tego zawsze na korzyść pełnego lasu |
| `tost_*` | czy jakość jest równoważna w ±`eq_margin` (domyślnie 0,5 pp) | zbiór (łącznie), przebieg (per zbiór, poprawka Nadeau–Bengio) | `equivalent` / `better` / `worse` / `inconclusive`; `datasets_equiv`: zbiory z równoważnością |
| `wilcoxon_control_*` | **test główny**: czy metoda różni się od kontroli | zbiór (mediana po przebiegach) | Holm po k − 1; `better`: metoda albo kontrola |
| `friedman_*`, `posthoc_control_*`, `nemenyi_*` | czy rangi metod się różnią | zbiór | decyzja Friedmana z F Imana–Davenporta; post-hoc tylko po jej odrzuceniu |
| `wilcoxon_pairs_*.csv` | wszystkie pary (dodatkowo) | zbiór | Holm po wszystkich parach: przy wielu metodach mała moc |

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

Liczby w tabeli są sprzed `FastTree` ([[trees#FastTree]]): wtedy każde `tree.predict`
płaciło ok. 0,07–0,1 ms za walidację wejścia. Proporcje `speedup_vs_full` są podobne, ale
`speedup_vs_rf` jest teraz wyraźnie wyższe — `rf.predict` dla jednej próbki kosztuje
kilkanaście ms (walidacja + joblib), wielokrotnie więcej niż własna pętla po drzewach.
Dlatego przyspieszenie podajemy względem obu odniesień. Od 2026-12-02 `rf_sklearn` liczy
ten sam soft voting na `FastTree` ([[reference#SklearnRF]]), więc w nowych wynikach
`speedup_vs_rf` nie zawiera już narzutu wywołania scikit-learn.

## Analiza interaktywna

Wyniki są w pliku, a nie w obiektach benchmarku, więc analiza zaczyna się od jego
wczytania. Z katalogu głównego:

```python
import sys
sys.path.insert(0, "analysis")               # moduły analysis/ (quick_inference jest zainstalowany)
import numpy as np, pandas as pd
from metrics import compute_metrics
from summary import aggregate, summary

f = "data/results/binary.parquet"
raw = pd.read_parquet(f)
m = compute_metrics(raw)                            # te same wiersze, tablice → metryki
summary(m)                                          # to samo, co python -m analysis.summary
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
w różnych uruchomieniach (różne `finished_at`) porównuj ostrożnie.

## Pełna analiza i raport

- [[binary]] (`python -m analysis.binary`, komórki `# %%`): klasyfikacja binarna — jakość
  (accuracy, balanced accuracy, precision/recall/F1 klasy rzadkiej, macro F1, MCC), koszt
  (drzewa na próbkę, też per klasa), zgodność z `full_voting` (ogólna, zbalansowana, na
  klasie rzadkiej), szybkość i testy z [[stat_tests]] (dwumianowy `agree ≥ pi` i McNemar
  per przejście, TOST ±0,5 pp z poprawką Nadeau–Bengio, Friedman + post-hoc, Wilcoxon
  z kontrolą). Domyślnie czyta szybki plik `binary_test.parquet` (seed 1, wszystkie
  foldy) budowany z `agreement/binary.parquet` (a bez niego ze starszych
  `binary_main.parquet` / `binary_full.parquet`); analiza jest na poziomie próbek
  i wczytuje plik w całości, więc pełny plik pięciu seedów może się nie zmieścić w pamięci.
- [[report]]: porównanie z dokumentu wymagań (WF-05–WF-07, [[Wymagania]]) dla
  klasyfikacji binarnej, wieloklasowej i regresji naraz; tabele (CSV, Markdown, LaTeX)
  i `report.md` z diagramami różnic krytycznych w `data/results/report/`:

  ```powershell
  python -m analysis.report                          # data/results/agreement/*.parquet
  python -m analysis.report data/results/agreement/binary.parquet --target 0.98 --eq-margin 0.005
  ```

  Z `--target` progi każdej rodziny metod są najpierw kalibrowane do tej zgodności na
  części walidacyjnej zbioru testowego (`--val-frac`).
