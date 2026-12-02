---
tags: [moduł, dane]
źródło: src/quick_inference/datasets/download.py
aliases: [download.py, data_download_real.py]
---

# download — `src/quick_inference/datasets/download.py`

Pobiera rzeczywiste zbiory z repozytorium UCI (`UCI = https://archive.ics.uci.edu/static/public`)
do `data/real_data/{binary,multiclass,regression}/` i zapisuje ich pochodzenie oraz
wprowadzone zmiany w `data/real_data/manifest.csv`. Lista zbiorów, kryteria doboru
i cytowania: [[Zbiory danych]].

```
python -m quick_inference.datasets.download                      # brakujące zbiory
python -m quick_inference.datasets.download --only adult,susy --force
```

- `--only a,b` — tylko wymienione zbiory (nazwy z `REGISTRY`; nieznana nazwa to błąd),
- `--force` — pobiera ponownie zbiory, które już są.

Bez `--force` zbiór jest pomijany, gdy jego plik `.parquet` istnieje **i** ma wiersz
w manifeście: plik bez wiersza (np. `susy.parquet` z 5 mln wierszy sprzed wprowadzenia
limitu) jest pobierany od nowa. Błąd jednego zbioru (np. sieć) nie zatrzymuje pozostałych;
na końcu skrypt wypisuje nieudane i kończy się kodem 1. Manifest jest zapisywany po każdym
zbiorze, przez plik tymczasowy i podmianę (`write_manifest`), więc przerwanie skryptu nie
zostawia uszkodzonego pliku. `setup_windows.bat` wywołuje skrypt zawsze (`--force-download` → `--force`).

## RealDataset
```python
@dataclass(frozen=True)
class RealDataset:
    name: str                       # nazwa pliku: data/real_data/{task}/{name}.parquet
    task: str                       # "binary" / "multiclass" / "regression"
    uci_id: int
    doi: str                        # "10.24432/…"
    target: Hashable                # kolumna celu w ramce z loadera
    drop: Sequence[str] = ()        # kolumny usuwane (identyfikatory, daty, wycieki celu)
    extra: Sequence[str] = ()       # kolumny pod własną nazwą, które nie są cechami
    loader: Callable | None = None  # surowa ramka; None = read_csv
    target_fn: Callable | None = None   # przekształcenie celu na końcu prepare
    max_rows: int = 100_000
    note: str = ""                  # zmiany robione przez loader, do manifestu
```
`classification` — `task != "regression"`. `REGISTRY` to lista 29 zbiorów (11 binarnych,
8 wieloklasowych, 10 regresyjnych).

## Loadery

- `read_csv` (domyślny) — `{UCI}/{id}/data.csv` (ta sama wersja, którą pobiera pakiet
  `ucimlrepo`); `"?"` jako brak, białe znaki wokół nazw kolumn usunięte (`online_news` ma
  nazwy ze spacją na początku).
- `open_zip(spec, plik)` — pobiera archiwum zbioru do pamięci. Loadery zipów:

| Loader | Plik w zipie | Uwagi |
|---|---|---|
| `load_miniboone` | `MiniBooNE_PID.txt` | 1. wiersz: liczba przypadków sygnału i tła; klasa z pozycji (najpierw sygnał); `-999` (brak pomiaru, 468 wierszy) → NaN |
| `load_susy` | `SUSY.csv.gz` | kolumna 0 to klasa |
| `load_sensorless` | `Sensorless_drive_diagnosis.txt` | rozdzielany spacjami, ostatnia kolumna (48) to klasa |
| `load_avila` | `avila/avila-tr.txt`, `avila/avila-ts.txt` | złączone; ostatnia kolumna (10) to kopista |
| `load_protein` | `CASP.csv` | cel `RMSD` |
| `load_year_msd` | `YearPredictionMSD.txt` | kolumna 0 to rok (cel) |
| `load_ct_slices` | `slice_localization_data.csv` | cel `reference` |
| `load_sgemm` | `sgemm_product.csv` | dodaje `Run (ms)` = średnia `Run1..Run4 (ms)` |

- `load_shuttle` — `data.csv` z pominiętym nagłówkiem: ma 8 nazw przy 10 polach w wierszu,
  więc `pandas` zrobiłby z dwóch pierwszych kolumn indeks.
- `load_occupancy` — `data.csv` to trzy sklejone pliki; nagłówki dwóch ostatnich są
  w danych (wiersze z `id == "date"`), przez co wszystkie kolumny byłyby napisami. Loader je
  usuwa i zamienia kolumny na liczby.

## prepare
```python
def prepare(df, spec, seed) -> tuple[pd.DataFrame, dict]
```
Wspólne przygotowanie surowej ramki, kolejno:
1. usuwa kolumny `spec.drop`;
2. kolumny `bool` → `int` (`online_shoppers`);
3. w klasyfikacji etykiety-napisy: usuwa białe znaki i końcową kropkę (`>50K.` w `adult`,
   ` 50000+.` w `census_kdd`);
4. usuwa wiersze z NaN w kolumnach liczbowych albo w celu; NaN w kolumnach kategorycznych
   zostaje ([[data#load_dataset]] daje mu kod −1);
5. w klasyfikacji usuwa klasy mające < `MIN_CLASS_ROWS = 100` wierszy, a pozostałe koduje
   jako `0..l−1` w porządku rosnącym etykiet;
6. przycina do `spec.max_rows` wierszy: w klasyfikacji losowanie warstwowe
   (`train_test_split(stratify=…)`, proporcje klas z dokładnością do jednego wiersza),
   w regresji proste; ziarno `seed` (skrypt podaje `SEED` z `config.toml`, [[config#config_seed]]);
7. stosuje `spec.target_fn` do celu.

Wiersze zachowują kolejność z pliku. `info`: `rows_raw`, `rows`, `n_classes` (`None`
w regresji), `label_map` (`{etykieta: kod}`) i `changes` (opisy kroków, które coś zmieniły,
poprzedzone `spec.note`). Testy: `tests/test_data_generate.py`.

## save
```python
def save(df, target, subdir, name, extra=()) -> None
```
Zapisuje `data/real_data/{subdir}/{name}.parquet` w formacie projektu:
1. Wyjmuje kolumnę celu `target` i kolumny `extra` (nie są cechami).
2. Cechy dostają nazwy `f0, f1, …`; kolumny `extra` wracają pod oryginalną nazwą
   (pomija je `drop_columns` w [[config]]), cel jako `target`.
3. Drukuje liczbę wierszy, cech, dodatkowych kolumn i klas.

## uci_metadata
```python
def uci_metadata(spec) -> dict
```
Autorzy (`creators`), rok (`year_of_dataset_creation`) i adres strony zbioru
(`repository_url`) z `https://archive.ics.uci.edu/api/dataset?id=`; ostrzega, gdy
`dataset_doi` różni się od `spec.doi`.

## manifest.csv

Wiersz na zbiór, w kolejności `REGISTRY`:

| Kolumna | Znaczenie |
|---|---|
| `name`, `task` | nazwa zbioru i podfolder |
| `path` | ścieżka względem `data/`, jak `dataset_path` w pliku wyników |
| `uci_id`, `doi`, `url` | identyfikator, DOI i strona zbioru w UCI |
| `license` | `CC BY 4.0` (sprawdzona na stronie każdego zbioru) |
| `creators`, `year` | autorzy (rozdzieleni `; `) i rok według API UCI; puste, gdy UCI ich nie podaje |
| `rows_raw`, `rows` | liczba wierszy przed i po [[#prepare]] |
| `n_features`, `n_classes` | liczba cech (bez kolumn `extra`) i klas (puste w regresji) |
| `label_map` | JSON `{oryginalna etykieta: kod}` (klasyfikacja) |
| `changes` | wprowadzone zmiany, rozdzielone `; ` (wymaga ich licencja CC BY) |
| `seed` | ziarno przycięcia do `max_rows` (`SEED` z configu) |
