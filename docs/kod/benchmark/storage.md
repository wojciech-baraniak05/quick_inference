---
tags: [moduł, benchmark, zapis]
źródło: src/quick_inference/benchmark/storage.py
aliases: [storage.py, plik wyników]
---

# storage — `src/quick_inference/benchmark/storage.py`

Format pliku wyników: **wszystkie przebiegi w jednym pliku Parquet** (kompresja `zstd`).
Wiersz = (przebieg, scenariusz, metoda); tylko dane surowe.

## Kolumny

| Grupa | Kolumny |
|---|---|
| `ARRAY_COLS` | `y_true`, `y_pred`, `n_used` — tablice, wartość na próbkę |
| `PROBA_COLS` | `y_proba`, `proba_classes` — opcjonalne: rozkład głosów (n · l, `float32`, tylko klasyfikacja / `save_proba`) i kolejność jego kolumn; tylko do metryk |
| `INDEX_COLS` | `test_idx` — opcjonalna: indeksy wierszy zbioru (`int32`) w kolejności `y_true`. Nie jest w `ARRAY_COLS`, bo starsze pliki jej nie mają, a [[metrics#compute_metrics]] wymaga wszystkich `ARRAY_COLS` |
| `ROW_COLS` | `mode`, `method`, `method_type`, `params`, `pi`, `delta`, `time_s`, `date` — zmieniają się w obrębie przebiegu |
| `PROVENANCE_COLS` | `config`, `git_rev` — skąd pochodzi wiersz (plik konfiguracji, [[#code_version]]) |
| kolumny przebiegu | wszystkie pozostałe: `dataset`, `dataset_path`, `seed`, `fold`, `folds`, `stratified`, `task`, `T`, `l`, `n_trees`, `max_depth`, `test_size`, `val_size`, `drop_columns`, `forest_data`, `n_train`, … |

`date` należy do `ROW_COLS`, bo metoda może być doliczona w późniejszym uruchomieniu.
`config` i `git_rev` nie należą do tożsamości przebiegu: ten sam przebieg z innego configu
albo commita zastępuje zapisany.

`method_type` i `params` opisują metodę (typ i wszystkie argumenty konstruktora jako JSON,
[[base#method_params / params_json]]), ale tożsamością wiersza zostaje nazwa `method`: muszą
być w `ROW_COLS`, inaczej byłyby kolumnami przebiegu i rozdzielałyby przebieg na metody.

## run_columns
```python
def run_columns(df) -> list[str]
```
Kolumny przebiegu: wszystko spoza `ROW_COLS`, `ARRAY_COLS`, `PROBA_COLS`, `INDEX_COLS` i `PROVENANCE_COLS`. Używana przez
[[metrics#compute_metrics]], [[summary#group_columns]].

## code_version
```python
def code_version(root) -> str | None
```
Skrócony (12 znaków) hash `HEAD` repozytorium `root`, z dopiskiem `-dirty`, gdy śledzone pliki
mają niezacommitowane zmiany; `None` bez gita albo poza repozytorium. Zapisywany w kolumnie
`git_rev` przez [[run]].

## proba_matrix
```python
def proba_matrix(row) -> ndarray (n, l) | None
```
Rozkład głosów wiersza jako macierz; `None`, gdy go nie ma (regresja,
`save_proba = false`, starszy plik; w plikach sprzed 2026-11-28 także `online`). Używana przez [[evaluation]].

## parse_params / expand_params
```python
def parse_params(value) -> dict
def expand_params(df, prefix="p_") -> pd.DataFrame
```
`parse_params`: wartość kolumny `params` jako słownik (brak → `{}`). `expand_params`: kopia
`df` z kolumną `p_<parametr>` dla każdego parametru występującego w `params` (wiersze bez
niego mają brak), np. `expand_params(raw).query("p_order == 'random'")`. Bez kolumny
`params` — kopia bez zmian.

## _row_ids
```python
def _row_ids(df, cols) -> list[tuple]
```
Tożsamość wiersza jako krotka wartości `cols`. `reindex` dodaje brakujące kolumny, a braki
(`NaN`) zamieniane są na `None` — kolumna, której starsze przebiegi nie miały, liczy się
jako `None`, a `NaN != NaN` nie psuje porównania.

## store_runs
```python
def store_runs(path, frames) -> Path
```
Dopisuje przebiegi ([[runner#to_frame]]) do pliku:
1. Wczytuje istniejący plik (jeśli jest) — **raz**, niezależnie od liczby ramek.
2. Klucz = wszystkie kolumny przebiegu ze wszystkich ramek + `mode` + `method`. Wiersz
   zostaje, jeśli żadna późniejsza ramka (stary plik jest pierwszą) nie ma wiersza
   o tym kluczu — to samo, co zastępowanie ramka po ramce (późniejsza wygrywa), ale bez
   kopiowania tabeli przy każdej ramce. Pozostałe wiersze zostają — także metody, których
   nowy przebieg nie liczył, i przebiegi z innymi ustawieniami (np. inne `max_depth`).
   Gdy nowa ramka ma kolumny przebiegu, których zapisane wiersze nie mają (plik ze starszej
   wersji benchmarku), `UserWarning`: takie wiersze liczą się jako inne przebiegi i zostają
   obok nowych, więc formaty lepiej trzymać w osobnych plikach (`out_file`).
3. Brak czegokolwiek do zapisu → `ValueError`.
4. Zapis do `<plik>.tmp` i atomowa podmiana (`replace`) — przerwany zapis nie psuje pliku.

Wołane przez [[suite#save]] ze wszystkimi częściami przebiegu naraz.

## StoredRuns
```python
StoredRuns(path)
stored.has(run, mode, method) -> bool
```
Tożsamości wierszy zapisanych w pliku: czyta tylko kolumny przebiegu oraz `mode`
i `method` (bez tablic, więc szybko nawet dla pliku setek MB). `has` mówi, czy wiersz
o metadanych przebiegu `run` (jak `Benchmark.metadata`: listy, słowniki i kolumny spoza
przebiegu, np. `config` i `git_rev`, są pomijane), scenariuszu i metodzie już jest — czyli
czy `store_runs` by go zastąpił; brak kolumny liczy się jako `None`, jak tam. Brak pliku =
pusty zbiór. Używane przez [[run]] z `--resume` / `skip_existing`, z tożsamością
złożoną przed treningiem lasu przez [[runner#run_settings]].

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### Plik wyników

`store_runs(path, frames)` czyta plik (jeśli jest), usuwa wiersze, które mają odpowiednik
o tej samej tożsamości w późniejszej ramce z `to_frame()`, dopisuje nowe, a potem zapisuje
całość przez plik tymczasowy i podmianę. Tożsamość wiersza to wartości wszystkich kolumn przebiegu (spoza
`ROW_COLS`, tablic i `PROVENANCE_COLS`, czyli `dataset`, `seed`, `fold` i ustawienia)
oraz `mode` i `method`;
brak kolumny (starszy przebieg) liczy się jako `None`. Do kolumn przebiegu należą m.in.
`dataset_path` (ścieżka zbioru względem `data/`), `folds`, `fold`, `test_size`
i `drop_columns`, więc zmiana podziału albo pominiętych kolumn nie nadpisuje wyników,
a foldy jednego seeda są osobnymi przebiegami. `test_idx` do tożsamości nie należy
(wynika z seeda i ustawień). `config` i `git_rev`
(`PROVENANCE_COLS`) opisują pochodzenie wiersza i do tożsamości nie należą. Stąd:

- powtórzenie z tymi samymi ustawieniami zastępuje wiersze metod, które policzyło,
  a wiersze innych metod tego przebiegu zostają,
- przebieg z innymi ustawieniami (np. `max_depth`, `val_size`) dopisuje się obok,
- nowe kolumny przebiegu w pliku starszego formatu: wiersze bez nich zostają obok nowych
  (`UserWarning`); lepiej zacząć nowy `out_file`,
- `date` nie należy do tożsamości: w jednym przebiegu mogą być wiersze z różnych
  uruchomień. Las i podział zależą tylko od seeda i ustawień, więc predykcje są
  porównywalne; czasy już mniej.

`run_columns(df)` zwraca kolumny przebiegu (wszystkie spoza `ROW_COLS`, `ARRAY_COLS`,
`PROBA_COLS`, `INDEX_COLS` i `PROVENANCE_COLS`);
korzysta z niej też analiza.

Formaty plików wynikowych: [[Formaty danych#Plik wyników]].
