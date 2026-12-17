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
| out-of-bag a zbiór walidacyjny | `val_size = 0.1` i bloki `hyper` / `own` / `margin` / `margin_pi` / `margin_wc` / `softmax` bez `calib` i z `calib = "val"` |
| koszt przy tej samej zgodności | kilka bloków każdej metody z różnym `pi` (MARGIN: różnym `k`) |
| wpływ wag klas lasu | `class_weight = ["none", "balanced"]` w `[forest.per_dataset.<zbiór>]`: dwa lasy na tym samym podziale; `analysis2` traktuje każdy jako osobną komórkę (zbiór, `class_weight`) |
| wpływ parametrów metod, kolejności drzew, `pi` (zgodność, drzewa, jakość) | gotowe `configs/agreement/<zadanie>/all.toml` (protokół niżej): wszystkie warianty metod naraz |
| czas | `configs/time/<zadanie>/` (protokół niżej): `binary/real.toml`, `multiclass/all.toml`, `regression/all.toml` |

`out_file` nie trzeba zmieniać przy nowym eksperymencie: ustawienia przebiegu są kolumnami
pliku, więc przebiegi z innym `n_trees` (kolumna `T`), `max_depth` czy `val_size` dopisują się obok.
Zastępowany jest tylko wiersz z tymi samymi ustawieniami, scenariuszem i metodą (np. po
poprawce w kodzie). Osobny plik przydaje się, gdy chcesz zachować oba wyniki takiego
powtórzenia.

## Uruchomienie i analiza

```powershell
python -m benchmark configs/agreement/binary/all.toml
python -m analysis2.binary_analysis          # CSV w data/results/analysis2/binary/
python -m analysis2.binary_analysis.view     # tabele i wykresy tych CSV (komórki # %%)
```

Wieloklasowa i regresja: `python -m analysis2.multiclass_analysis` /
`python -m analysis2.regression_analysis` (plik wyników, liczba drzew i metody są na
początku ich `data.py`). Analiza obejmuje wybrane warianty metod na plikach celu zgodności
([[binary_analysis]], [[multiclass_analysis]], [[regression_analysis]]); wyniki szybkich
sprawdzeń z `configs/check/` czyta się wprost z pliku (niżej, [[#Analiza interaktywna]]).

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
- **Wszystkie warianty metod** (siatka jeden czynnik naraz; w wieloklasowej wybrany
  zestaw pięciu metod, w regresji mała pełna siatka,
  [[Konfiguracja#Gotowe konfiguracje]]), tylko `batch`, `n_repeats = 1`: czas nie jest
  mierzony, analiza pomija metryki czasu.
- Trzy zadania mogą liczyć się równolegle (`python -m benchmark ...` w trzech terminalach);
  `--resume` jest tu bezpieczne, bo czasy nie są wynikiem.
- **Analiza**: `python -m analysis2.<zadanie>_analysis` czyta plik
  `data/results/agreement/<zadanie>.parquet` las po lesie ([[binary_analysis]]).

**Czas** — `configs/time/<zadanie>/`. Zasady pomiaru: jedna sesja dla całego
pliku, bez `--resume` i z `skip_existing = false` (czasy metod z różnych sesji nie są
porównywalne), zasilanie sieciowe, bez innego obciążenia komputera, `n_repeats >= 3`.
Pierwszy config, `configs/time/binary/real.toml`: 11 rzeczywistych zbiorów binarnych,
1 seed × 5 foldów, `batch` i `online` (`n_online = 500`), `n_repeats = 5`, `rf_sklearn`,
lasy jak w celu zgodności (501 drzew, głębokość 5). Metody przy `pi = 0.98`, kolejność
`fixed`, kalibracja out-of-bag: `IB_pi98`, `HYPER_pi98` i `_bal`, `OWN_lam{0.25,0.5,0.75}_pi98`,
`GLEE_pi98`, `MARGIN_k{-1,0,1,2}`, `MARGINWC_k{-1,0,1,2}_norm`. Wyniki
`data/results/time/binary_real.parquet`.

Wieloklasowa, `configs/time/multiclass/all.toml`: wszystkie 17 zbiorów zadania, ten sam
protokół i te same metody i lasy co w celu zgodności (bez lasu z `class_weight = "balanced"`).
Wyniki `data/results/time/multiclass.parquet`.

Regresja, `configs/time/regression/all.toml`: wszystkie 16 zbiorów zadania, ten sam protokół
(1 seed × 5 foldów, `n_online = 500`, `n_repeats = 5`) i dokładnie te same metody i lasy co
w celu zgodności. Wyniki `data/results/time/regression.parquet`.

Oczekiwana moc: przy N = 16–19 zbiorach najmniejsze możliwe p Wilcoxona (2/2ᴺ) jest mniejsze
od progu Holma także przy ponad 70 porównaniach z kontrolą (0,05/73), więc test może odrzucić H0,
choć z mniejszą mocą niż przy kilku metodach. Najmniejsze możliwe p jest w kolumnie
`min_possible_p` tabeli `T3_wilcoxon.csv`.

## Jak czytać testy statystyczne

Testy liczy `analysis2/common/` ([[common]]), tabele opisuje [[binary_analysis#Pliki]].
Jednostką testów między metodami jest komórka (zbiór, `class_weight`), z wartością uśrednioną
po przebiegach (seed, fold); odniesieniem testów par jest metoda własna (`PROPOSED`).

| Tabela | Pytanie | Jak czytać |
|---|---|---|
| `T2_main.csv` | ile wynosi metryka metody na komórce | średnia po przebiegach z przedziałem 95%: t z wariancją Nadeau–Bengio, dla `wr` / `dis` bootstrap BCa |
| `T3_friedman.csv`, `T3_ranks.csv` | czy rangi metod się różnią | Friedman i średnie rangi z CD Nemenyiego (diagramy CD w `view.py`) |
| `T3_wilcoxon.csv` | **test główny**: czy `PROPOSED` różni się od metody | Wilcoxon po komórkach, Holm, średnia różnica z przedziałem, korelacja rangowo-dwuseryjna |
| `T3_within_dataset.csv`, `T3_wtl.csv` | na ilu komórkach `PROPOSED` wygrywa | różnica na każdej komórce (Nadeau–Bengio, Holm po komórkach), wygrane / remisy / porażki |
| `S4_sensitivity.csv`, `S4_pi_target.csv` | czy metody dotrzymują `pi` | odsetek zbiorów z `agree ≥ target` i stratą ≤ `loss`; cel `pi` a obserwowana zgodność |
| `T6_speed.csv` | jakie jest przyspieszenie | czas `full_voting` / czas metody na tym samym lesie, z pliku celu czasu |

## Jak czytać wyniki

- **Zgodność** (`agree`: zgodność z pełnym lasem). Dla IB powinna być ≥ `pi`, zwykle jest *znacznie* wyższe
  (np. 0,997 przy `pi = 0.98`): `pi` to minimalne prawdopodobieństwo zgodności w chwili
  stopu, a większość próbek jest daleko od granicy decyzyjnej. HYPER i OWN dają zgodność
  bliską `pi` (gwarancja średnia). MARGIN nie ma `pi` — jego zgodność zależy od `k`;
  MARGINPI i MARGINWC mają `pi` (zgodność na zbiorze kalibracyjnym, MARGINWC bardzo
  zachowawczo, [[Metoda MARGIN#Wariant własny: MARGINWC]]).
- **Porównuj przy tej samej zgodności, nie przy tym samym `pi`.** Metody o tym samym `pi`
  dają różne gwarancje ([[Przegląd metod#Jak metody się od siebie różnią]]). Kilka
  `pi` / `k` jednej rodziny daje krzywą (zgodność, koszt), z której odczytuje się koszt
  potrzebny do zadanej zgodności.
- **Klasa rzadka.** Zgodność bliska 1 nie wyklucza, że metoda gubi predykcje klasy
  rzadkiej ([[Metoda HYPER#Czego się spodziewać]]).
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
wczytania czytnikami [[storage]]. Z katalogu głównego:

```python
import numpy as np, pandas as pd
from benchmark.storage import iter_runs, read_identity, read_results

f = "data/results/check/binary.parquet"
raw = read_results(f)                               # cały plik (tylko małe pliki)
ids = read_identity(f)                              # bez kolumn tablicowych

# zgodność z pełnym lasem w każdym przebiegu, bez wczytywania całego pliku
for run in iter_runs(f):
    batch = run[run["mode"] == "batch"].set_index("method")
    full = batch.loc["full_voting", "y_pred"]
    agree = {m: np.mean(y == full) for m, y in batch["y_pred"].items()}

# dane per próbka: rozkład liczby drzew IB na jednym zbiorze, wszystkie seedy
r = raw.query("mode == 'batch' and method == 'IB_pi98' and dataset == 'binary_check'")
np.bincount(np.concatenate(r["n_used"].to_numpy()))
```

Duże pliki (cel zgodności) czytaj przebieg po przebiegu (`iter_runs`): pięć seedów zajmuje
w pandas ok. 17 GB. Czasy metod policzonych w różnych uruchomieniach (różne `finished_at`)
porównuj ostrożnie.

## Pełna analiza

[[binary_analysis]], [[multiclass_analysis]] i [[regression_analysis]] (wspólny kod:
[[common]]) liczą z pliku celu zgodności metryki przebiegów (jakość, różnica jakości
z pełnym lasem, zgodność, `wr = 1 − n_used / T`), tabele z przedziałami, testy rangowe
i przyspieszenie z pliku celu czasu. Wynikiem są pliki CSV w `data/results/analysis2/<zadanie>/`
i notatniki `view.py` z wykresami.
