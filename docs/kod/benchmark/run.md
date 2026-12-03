---
tags: [moduł, skrypt]
źródło: benchmark/run.py
aliases: [run.py, testing.py]
---

# run — `benchmark/run.py`

Pętla benchmarku: zbiór → seed → fold → wariant lasu → las(y) → nowe instancje metod →
pomiar → zapis.
Uruchomienie z katalogu głównego repozytorium (`__main__.py` woła [[#main]]):

```powershell
python -m benchmark                                    # config.toml
python -m benchmark configs/agreement/binary/all.toml
python -m benchmark configs/agreement/binary/all.toml --resume
```

Do 2026-12-02 był to skrypt `src/testing.py` bez funkcji (komórki `# %%`), uruchamiany
z `src/`, a plik configu trafiał do zmiennej środowiskowej `QI_CONFIG` przed importem
`config` ([[Decyzje projektowe#Pakiet quick_inference]]).

## main
```python
def main(argv=None) -> None
```
`argparse`: opcjonalna ścieżka configu (domyślnie `config.toml`; względem bieżącego
katalogu albo katalogu głównego, [[config#config_path]]) i `--resume`. Wczytuje
[[config#load_config]] i uruchamia [[#BenchmarkRun]].

## TrainData / Split

```python
class TrainData(NamedTuple): X, y, X_val=None, y_val=None
@dataclass(frozen=True)
class Split: seed, fold, test_idx, X_test, y_test, train: dict[TrainSet, TrainData]
```
`TrainData` to dane jednego lasu: część ucząca i (tylko las `"train_no_val"`) zbiór
walidacyjny, którego las nie widział. `Split` to jeden podział zbioru (seed, fold): zbiór
testowy z indeksami wierszy (`test_idx`) i dane każdego lasu. Do 2026-12-03 dane lasu były
krotką `(X, y, X_val, y_val)` rozpakowywaną po pozycji, a `run_forest` brał 9 argumentów.

## plan_forests
```python
def plan_forests(cfg, methods) -> list[TrainSet]
```
Lasy jednego podziału. Czy dzielić między nie metody, mówi
`BenchmarkRun.split_methods = val_size > 0 and val_forest == "separate"`.

### Wybór lasów

| Warunek | lasy | Dzielenie metod |
|---|---|---|
| `val_size == 0` | `["train"]` | nie |
| `val_forest == "shared"` | `["train_no_val"]` | nie |
| jest metoda z `calib = "val"` | `["train", "train_no_val"]` | tak |
| brak metod `calib = "val"` | `["train"]` | tak |

Przy dzieleniu [[methods#methods_for_forest]] daje lasowi `train` metody OOB i bez
kalibracji, a lasowi `train_no_val` metody `calib = "val"`. Odniesienia idą do obu.

## print_header
Wydruk ustawień przed pierwszym lasem: config i wersja kodu, tryb podziału (`5-fold
cross-validation per seed` albo `train/test split`), las, lasy na podział, nadpisania
`per_dataset` — także dla zbiorów spoza listy, z dopiskiem „ignored”, żeby literówka była
widoczna, i z liczbą lasów na podział przy wariantach lasu — metody i plik wyników.

## iter_splits
```python
def iter_splits(cfg, X, y, stratified) -> Iterator[Split]
```
Dla każdego seeda i (fold, train_idx, test_idx) z [[data#make_splits]] [[#TrainData / Split|Split]]:
las `"train"` = `TrainData(X[train_idx], y[train_idx])`, a przy `val_size > 0` także
`"train_no_val"` = część ucząca bez zbioru walidacyjnego ([[data#val_split]], `val_size`
całego zbioru, stratyfikowany jak podział) razem z `X_val, y_val`.

## run_metadata
```python
def run_metadata(cfg, dataset, split, train_set, forest, git_rev) -> dict
```
Metadane przebiegu w jednym miejscu: `dataset` (słownik zbioru z [[#run_dataset]]:
`dataset, dataset_path, stratified, drop_columns`), `seed, folds, fold, test_size`
(faktyczny udział testu), `val_size, train_set, max_depth, class_weight` (`None` = las bez
wag), `n_train, sklearn_soft_voting`
i pochodzenie: `config` (ścieżka configu względem katalogu głównego) i `git_rev`
([[storage#code_version]]). Razem z [[measure#run_settings]] (`task, T, l, n_test,
n_online, n_repeats`) stają się kolumnami pliku ([[storage#Kolumny]]). Liczby drzew nie ma
osobno: to kolumna `T` (do 2026-12-03 była też kolumna `n_trees`, zawsze równa `T`).

## BenchmarkRun

Stan jednego uruchomienia: config, `out_file`, [[storage#BenchmarkSuite]], przy wznawianiu
[[storage#StoredRuns]], zgłoszone już pominięcia metod i licznik pominiętych par. Do
2026-12-03 klasa nazywała się `Runner`.

### BenchmarkRun — konstruktor
- `resume = --resume or skip_existing`.
- [[methods#build_methods]] raz — tylko walidacja configu przed pierwszym lasem i lista
  nazw; [[#plan_forests]]; `split_methods`; [[data#find_datasets]].
- `BenchmarkSuite(out_file)` sprawdza format pliku wyników i scala części przerwanego
  przebiegu.

### run
[[#print_header]], [[#run_dataset]] dla każdego zbioru, na końcu [[storage#save]] — scala
części z `out_file` jednym zapisem. Gdy się nie uda (np. plik otwarty w innym programie),
kończy się komunikatem, a części zostają do następnego uruchomienia. Metryki liczy się
osobno: `python -m analysis.summary` ([[summary]]).

### run_dataset
[[data#load_dataset]], [[data#can_stratify]] (klasyfikacja i każda klasa ma
>= max(folds, 2) próbek; inaczej ostrzeżenie i podział bez stratyfikacji),
[[config#forest_variants]] zbioru i słownik zbioru (`drop_columns`: kolumny faktycznie
pominięte w tym pliku, `""` = żadna), a potem [[#run_metadata]] i [[#run_forest]] dla każdego
[[#TrainData / Split|Split]] z [[#iter_splits]], każdego wariantu lasu (np.
`class_weight = ["none", "balanced"]`: dwa lasy na tym samym podziale, porównanie w parach)
i każdego lasu z [[#plan_forests]]. Wariant `class_weight` widać w wierszu postępu (`cw=...`).

### todo_methods
Nowe instancje metod dla lasu ([[methods#build_methods]], przy dzieleniu
[[methods#methods_for_forest]]). **Nowe instancje dla każdego lasu** — `fit` dopasowuje
tablice do `T` i `l`, a kalibracja zależy od lasu. Wyniki pośrednie wspólne dla metod
jednego lasu (predykcje out-of-bag i walidacyjne, ranking MARGIN, tablice HYPER,
kalibracja regresji) liczone są raz na las ([[base#forest_memo]]).

**Wznawianie** (`--resume`, `skip_existing`): tożsamość przebiegu jest składana przed
treningiem z metadanych i [[measure#run_settings]] (`T = n_trees`, `l` = liczba klas
w `y_f`), a [[storage#StoredRuns]] mówi, które pary (metoda, scenariusz) już są w pliku;
metody, które mają wiersze dla wszystkich scenariuszy, odpadają. Zastrzeżenia:
[[Konfiguracja]].

### run_forest
```python
def run_forest(split, train_set, forest, metadata) -> None
```
```
data = split.train[train_set]
methods = todo_methods(...)          # nic nie zostało -> las pominięty (bez treningu)
rf = train_forest(data.X, data.y, ...)
fm = ForestMethods(rf, data.X, data.y, data.X_val, data.y_val); fm.add_method(...) dla każdej metody  # fit
b = Benchmark(fm, split.X_test, split.y_test, metadata, n_online, n_repeats, save_proba, split.test_idx)
b.run(modes); suite.add(b)           # część w <out_file>.parts/
log: czas całkowity, train, fit (suma), run, 3 najwolniejsze fity
```

- Błędy `ValueError` / `FileNotFoundError` w `add_method` (np. brak tablicy IB, za dużo
  stanów HYPER, `calib="val"` bez zbioru walidacyjnego) **pomijają metodę** z komunikatem
  pokazanym raz na parę (metoda, błąd).
- Las, metody i benchmark są zmiennymi lokalnymi funkcji, więc pamięć wraca po zapisie
  przebiegu (wcześniej służyło temu `Benchmark.release()`).
- Log lasu: zbiór, `seed=` i `fold=` (przy walidacji krzyżowej), `train` (trening), `fit`
  (suma `fit` metod, [[measure#add_method]]), `run` (pomiary i rozkład głosów) i trzy
  najwolniejsze `fit` — pokazuje, gdzie idzie czas.

Zobacz też: [[Architektura]].
