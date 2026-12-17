---
tags: [moduł, benchmark, zapis]
źródło: benchmark/storage.py
aliases: [storage.py, plik wyników, suite, suite.py, BenchmarkSuite]
---

# storage — `benchmark/storage.py`

Wszystko o pliku wyników w jednym miejscu: **format** (grupy i kolejność kolumn, wersja),
**zapis** ([[#BenchmarkSuite]]: część po każdym przebiegu; [[#store_runs]]: strumieniowe scalanie
z plikiem) i **odczyt** ([[#read_results]], [[#iter_runs]], [[#read_identity]],
[[#StoredRuns]], [[#proba_matrix]]). Plik to
wszystkie przebiegi w jednym Parquet (kompresja `zstd`), wiersz = (przebieg, scenariusz,
metoda), tylko dane surowe. Do 2026-12-03 `BenchmarkSuite` był w osobnym module `suite.py`.
Warstwy pomiaru ([[measure]]) nie importuje: [[#add]] dostaje gotową ramkę. Dzięki temu
czytniki dla `analysis2/` nie ładują sklearn ani metod.

## Kolumny

Grupy w kolejności zapisu (`COLUMNS`; [[#order_columns]]). Pełny opis kolumn:
[[Formaty danych#Plik wyników]].

| Grupa | Kolumny |
|---|---|
| `RUN_COLS` | `dataset`, `dataset_path`, `task`, `seed`, `folds`, `fold`, `stratified`, `test_size`, `val_size`, `train_set`, `drop_columns`, `T`, `max_depth`, `class_weight`, `model`, `bag_max_features`, `l`, `n_train`, `n_test`, `n_online`, `n_repeats`, `sklearn_soft_voting` — tożsamość przebiegu |
| `METHOD_COLS` | `mode`, `method`, `method_type`, `params`, `pi`, `delta` — scenariusz i metoda |
| `TIME_COLS` | `time_s` |
| `ARRAY_COLS` | `y_true`, `y_pred`, `n_used` — tablice, wartość na próbkę |
| `INDEX_COLS` | `test_idx` — opcjonalna: indeksy wierszy zbioru (`int32`) w kolejności `y_true`. Nie jest w `ARRAY_COLS`, bo starsze pliki jej nie mają, a analiza wymaga wszystkich `ARRAY_COLS` |
| `PROBA_COLS` | `y_proba`, `proba_classes` — opcjonalne: rozkład głosów (n · l, `float32`, tylko klasyfikacja / `save_proba`) i kolejność jego kolumn; tylko do metryk |
| `PROVENANCE_COLS` | `config`, `git_rev`, `finished_at` — skąd pochodzi wiersz (plik konfiguracji, [[#code_version]], koniec pomiaru) |

`RUN_COLS` ustala tylko **kolejność**. Kolumną przebiegu jest każda kolumna spoza
pozostałych grup ([[#run_columns]]), więc pliki formatu 1 (z `n_trees`, bez `fold`) grupują
się w analizie poprawnie. Pochodzenie nie należy do tożsamości: ten sam przebieg z innego
configu, commita albo dnia zastępuje zapisany. `class_weight` (od 2026-12-03) jest pusty
dla lasu bez wag, tak jak brakująca kolumna w starszych plikach, więc ich wiersze nadal się
zastępują i wznawiają. Tak samo `model` i `bag_max_features` (od 2026-12-17): puste dla lasu
losowego, więc bez podbijania `FORMAT_VERSION`; przy scalaniu kolumna pusta w jednym źródle
i `double` w drugim daje `double`. `method_type` i `params` opisują metodę
([[base#method_params / params_json]]), ale tożsamością wiersza zostaje nazwa `method`.

## Wersja formatu

`FORMAT_VERSION = 2`, zapisywana w metadanych Parquet pod kluczem `qi_format` (w pliku
wyników i w częściach). Brak klucza = format 1 (przed 2026-12-03). `LEGACY_NAMES`: nazwy
formatu 1 → obecne (`forest_data` → `train_set`, `date` → `finished_at`).

### file_format / check_format
```python
def file_format(path) -> int
def check_format(path) -> None
```
`file_format` czyta wersję ze schematu (bez danych). `check_format` zgłasza `ValueError`
(„use a new out_file”), gdy wersja różni się od `FORMAT_VERSION`. Wołane przez
[[#store_runs]], [[#StoredRuns]] i [[#recover]] — ten ostatni sprawdza plik i części
**na starcie**, więc błąd nie wychodzi dopiero przy scalaniu po całym
benchmarku. Uzasadnienie: [[Decyzje projektowe#Wersja formatu pliku wyników]].

## is_run_column / run_columns / order_columns
```python
def is_run_column(name) -> bool
def run_columns(df) -> list[str]
def order_columns(df) -> pd.DataFrame
```
`is_run_column`: czy kolumna należy do tożsamości przebiegu (spoza `METHOD_COLS`,
`TIME_COLS`, tablic i `PROVENANCE_COLS`). Nazwę formatu 1 ocenia według `LEGACY_NAMES`
(tam `date` to pochodzenie), więc ta sama reguła działa dla pliku dowolnego formatu i dla
ramki po [[#read_results]]; wszystkie miejsca, które wybierają kolumny przebiegu
(`StoredRuns`, `store_runs`, `iter_runs`, `read_identity`),
korzystają tylko z niej. Do 2026-12-06 dwie z nich same tłumaczyły nazwy, a dwie nie. `run_columns`: takie kolumny `df`; używana przez
`StoredRuns` i [[#store_runs]]. `order_columns`: kolumny w kolejności
`COLUMNS`, nieznane na końcu; stosowana do ramek źródłowych [[#store_runs]].

## read_results
```python
def read_results(path, **kwargs) -> pd.DataFrame
```
`pd.read_parquet(path, **kwargs)` z nazwami z `LEGACY_NAMES` zamienionymi na obecne. Plik
dowolnego formatu; do pracy interaktywnej ([[Badania#Analiza interaktywna]]).

## proba_matrix
```python
def proba_matrix(row) -> ndarray (n, l) | None
```
Rozkład głosów wiersza jako macierz; `None`, gdy go nie ma (regresja,
`save_proba = false`, starszy plik; w plikach sprzed 2026-11-28 także `online`). Dziś nic w repozytorium jej nie używa (używał jej usunięty `analysis/`).

## StoredRuns
```python
StoredRuns(path)
stored.has(run, mode, method) -> bool
```
Tożsamości wierszy zapisanych w pliku: czyta tylko kolumny przebiegu oraz `mode`
i `method` (bez tablic, więc szybko nawet dla pliku setek MB). `has` mówi, czy wiersz
o metadanych przebiegu `run` ([[run#run_metadata]]; kolumny spoza przebiegu, np.
`config` i `git_rev`, są pomijane), scenariuszu i metodzie już jest — czyli czy
`store_runs` by go zastąpił. Brak pliku = pusty zbiór; plik innego formatu → `ValueError`.
Używane przez [[run]] z `--resume` / `skip_existing`, z tożsamością złożoną przed
treningiem lasu przez [[run#run_metadata]].

## code_version
```python
def code_version(root) -> str | None
```
Skrócony (12 znaków) hash `HEAD` repozytorium `root`, z dopiskiem `-dirty`, gdy śledzone pliki
mają niezacommitowane zmiany; `None` bez gita albo poza repozytorium. Zapisywany w kolumnie
`git_rev` przez [[run]].

## _row_ids
```python
def _row_ids(df, cols) -> list[tuple]
```
Tożsamość wiersza jako krotka wartości `cols`. `reindex` dodaje brakujące kolumny, a braki
(`NaN`) zamieniane są na `None` — `NaN != NaN` nie psuje porównania.

## store_runs
```python
def store_runs(path, frames) -> Path
```
Dopisuje przebiegi do pliku; `frames` to ramki albo ścieżki plików części (tak woła
[[#save]]). Tą samą funkcją [[#add]] zapisuje pojedynczą część (`store_runs(część, [ramka])`
— nowy plik z jednym przebiegiem), więc plik wyników i części mają jeden zapis: kolejność
kolumn, `qi_format`, podmiana przez plik tymczasowy. Do 2026-12-06 części zapisywał osobny
`_write_parquet`. Zapis **strumieniowy**: pamięć nie rośnie z rozmiarem pliku.
1. Plik innego formatu → `ValueError` ([[#file_format / check_format]]). Brak źródeł →
   `ValueError`.
2. Z istniejącego pliku (jeśli jest) i z każdego źródła czyta tylko kolumny tożsamości (bez
   tablic).
3. Klucz = wszystkie kolumny przebiegu ze wszystkich źródeł + `mode` + `method`. Wiersz
   zostaje, jeśli żadne późniejsze źródło (stary plik jest pierwszym) nie ma wiersza
   o tym kluczu — późniejsze wygrywa. Pozostałe wiersze zostają — także metody, których
   nowy przebieg nie liczył, i przebiegi z innymi ustawieniami (np. inne `max_depth`).
4. Wspólny schemat źródeł (`pa.unify_schemas`, np. kolumna pusta w jednym i `double`
   w drugim; brakująca kolumna → pusta), kolumny w kolejności `COLUMNS`, `qi_format`, bez
   metadanych pandas.
5. Zapis `ParquetWriter` do `<plik>.tmp` **przebieg po przebiegu**: wiersze przebiegu ze
   wszystkich źródeł (np. po `--resume` część metod jest w pliku, część w nowych częściach)
   trafiają razem do jednej grupy wierszy Parquet. Źródła czytane są grupa wierszy po
   grupie (jedna w pamięci na źródło). Potem atomowa podmiana (`replace`) — przerwany zapis
   nie psuje pliku.

Wynik jest taki sam jak przy dawnym scalaniu w pandas (sprawdzone na zastępowaniu wierszy,
przebiegu rozdzielonym między źródła i powtórzeniu w jednej ramce). Szczyt pamięci przy
scaleniu do pliku 30 i 60 przebiegów po 80 metod × 40 000 próbek: 0,74 i 0,81 GB.

## iter_runs
```python
def iter_runs(path, columns=None) -> Iterator[pd.DataFrame]
```
Plik wyników przebieg po przebiegu (ramka na przebieg, nazwy jak w [[#read_results]]),
bez wczytywania całości; `columns` zawęża kolumny (kolumny przebiegu dochodzą zawsze).
Kolumny przebiegu wybiera [[#is_run_column / run_columns / order_columns|is_run_column]]
(z nazwami formatu 1). Plik zapisany przez [[#store_runs]] ma przebieg w jednej grupie wierszy;
w starszym układzie czytane są razem kolejne grupy, które dzielą jakiś przebieg (plik
z jedną grupą wierszy — w całości). Używa go `analysis2` ([[common]]).

## read_identity
```python
def read_identity(path, extra=()) -> pd.DataFrame
```
Kolumny przebiegu, `mode`, `method` i `extra` całego pliku, bez tablic (tanio), z nazwami
jak w [[#read_results]].

## BenchmarkSuite

Zapisuje każdy benchmark **od razu po policzeniu** jako mały plik części obok pliku
wyników (`<out_file>.parts/000000.parquet`, ...), więc przerwany benchmark nie traci
gotowych przebiegów. Na końcu [[#save]] scala części z plikiem wyników **jednym**
strumieniowym przepisaniem. Wyników nie trzyma w pamięci.

### BenchmarkSuite — konstruktor
```python
BenchmarkSuite(out_file)
```
`out_file` jako `Path`, katalog części `parts_dir = <out_file>.parts`, licznik
`n_runs = 0`, lista `_unsaved` przebiegów, których części nie udało się zapisać. Bez
operacji na plikach.

### recover
```python
def recover() -> None
```
Woła ją [[run#BenchmarkRun]] przed pierwszym przebiegiem. Sprawdza format pliku wyników
i części ([[#file_format / check_format]]). Jeśli w `parts_dir` zostały części po
przerwanym przebiegu, od razu je scala ([[#save]]), z komunikatem. Do 2026-12-06 robił to
konstruktor.

### parts
```python
def parts() -> list[Path]
```
Zapisane, jeszcze nie scalone części, w kolejności dodania (nazwy z numerem
zapisanym zerami z przodu).

### add
```python
def add(frame: pd.DataFrame) -> None
```
1. Ramka przebiegu ([[measure#measure_forest]] z kolumnami przebiegu z
   [[run#run_metadata]]) → do `_unsaved`, `n_runs += 1`.
2. Zapis zaległych ramek jako kolejnych części (numer po ostatniej istniejącej części)
   przez [[#store_runs]]. `OSError` **nie przerywa**
   benchmarku: komunikat, a przebieg czeka do następnego `add()` albo `save()`.

### save
```python
def save() -> Path
```
Zapisuje zaległe ramki jako części, potem [[#store_runs]] ze ścieżkami wszystkich części
naraz (czytanymi strumieniowo) i usuwa części (oraz pusty katalog). Gdy scalanie się nie uda (np. plik wyników
otwarty w innym programie), błąd przechodzi dalej, a części zostają: scali je następne
`save()` albo następne uruchomienie z tym samym `out_file`. Zwraca ścieżkę pliku.

### `__len__`
Liczba dodanych przebiegów (`n_runs`).

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### Tożsamość wiersza

Tożsamość wiersza to wartości wszystkich kolumn przebiegu oraz `mode` i `method`. Do kolumn
przebiegu należą m.in. `dataset_path` (ścieżka zbioru względem `data/`), `folds`, `fold`,
`test_size` i `drop_columns`, więc zmiana podziału albo pominiętych kolumn nie nadpisuje
wyników, a foldy jednego seeda są osobnymi przebiegami. `test_idx` do tożsamości nie należy
(wynika z seeda i ustawień). Stąd:

- powtórzenie z tymi samymi ustawieniami zastępuje wiersze metod, które policzyło,
  a wiersze innych metod tego przebiegu zostają,
- przebieg z innymi ustawieniami (np. `max_depth`, `val_size`) dopisuje się obok,
- `finished_at` nie należy do tożsamości: w jednym przebiegu mogą być wiersze z różnych
  uruchomień. Las i podział zależą tylko od seeda i ustawień, więc predykcje są
  porównywalne; czasy już mniej.

### Dlaczego części, a nie dopisywanie do pliku po każdym przebiegu

- Wcześniej każde `add()` wołało `store_runs`: odczyt całego pliku wyników, porównanie
  tożsamości wiersz po wierszu i zapis od nowa. Pliki z `y_proba` mają setki MB
  (`regression_full.parquet` ok. 520 MB), więc koszt rósł kwadratowo z liczbą przebiegów.
- Teraz po przebiegu zapisywana jest tylko jego ramka (kilka MB), a plik wyników jest
  czytany i zapisywany raz, na końcu, i to strumieniowo: przy pięciu seedach i ~75 metodach
  plik binarny w pandas miałby ~17 GB ([[Decyzje projektowe#Cele: zgodność i czas]]).
- Kolejność części = kolejność dodania, a `store_runs` przy kilku ramkach o tej samej
  tożsamości bierze późniejszą, więc wynik jest taki sam jak przy dopisywaniu po kolei.
- Analiza (`analysis2/`) czyta tylko plik wyników; przebiegi w częściach (przerwany
  benchmark) widać w nim dopiero po scaleniu.

### Wznawianie

`BenchmarkSuite` niczego nie pomija. Pomijanie już policzonych metod robi [[run#todo_methods]]
z `--resume` (albo `skip_existing = true`) na podstawie [[#StoredRuns]], po scaleniu
części przerwanego przebiegu w [[#recover]].

Formaty plików wynikowych: [[Formaty danych#Plik wyników]].
