---
tags: [moduł, benchmark, dane]
źródło: benchmark/data.py
aliases: [data.py]
---

# data — `benchmark/data.py`

Zbiory danych i trening lasu (albo baggingu modeli liniowych / małych sieci) do
benchmarku. `DATA_DIR` = `<repo>/data` (z [[paths]]), `TASKS` =
`("classification", "regression")`, `BAGGING_MODEL` — wyrażenie regularne nazw modeli
`^bagging_(lr|linsvc|mlp\d+(x\d+)*)$`, `BAGGING_CLASS_WEIGHTS = (None, "balanced")` — wagi
klas członka baggingu, `BAG_MAX_FEATURES = 0.7` — domyślny udział cech
członka baggingu.

## find_datasets
```python
def find_datasets(paths: Iterable[str]) -> list[Path]
```
Każda ścieżka jest względna do `data/`:
- folder → wszystkie `*.parquet` w nim (posortowane),
- plik → ten plik,
- nie istnieje → `FileNotFoundError`.

## dataset_path
```python
def dataset_path(path) -> str
```
Ścieżka zbioru do kolumny `dataset_path` pliku wyników: względem `data/`
(np. `generated/binary/imbalanced.parquet`), dla pliku spoza `data/` bezwzględna. Odróżnia
zbiory o tej samej nazwie pliku z różnych folderów (`dataset` to tylko nazwa bez `.parquet`).

## dropped_columns
```python
def dropped_columns(path, drop_columns) -> list[str]
```
Kolumny z `drop_columns`, które [[#load_dataset]] faktycznie pominie w tym pliku — ze schematu
Parquet, bez wczytywania danych. Zapisywane w kolumnie `drop_columns` (po przecinku).

## load_dataset
```python
def load_dataset(path, drop_columns=()) -> (X, y)
```
1. `pd.read_parquet`.
2. Cechy = wszystkie kolumny poza `target` i `drop_columns` (brak kolumny z
   `drop_columns` nie jest błędem — np. `year`, `CO` w `gas_turbine`).
3. Kolumny nieliczbowe → kody kategorii (`astype("category").cat.codes`).
4. `X` jako `float`, `y = df["target"]`.

Format plików: [[generate]], [[download]].

## can_stratify
```python
def can_stratify(y, task, folds=0) -> bool
```
Czy podział może być stratyfikowany: klasyfikacja i każda klasa ma co najmniej
`max(folds, 2)` próbek (`StratifiedKFold` wymaga co najmniej `folds`, `train_test_split`
ze stratyfikacją dwóch). Regresja: zawsze `False`. Wynik trafia do kolumny `stratified`.

## make_splits
```python
def make_splits(y, seed, folds=0, test_size=0.3, stratified=False) -> Iterator[(fold, train_idx, test_idx)]
```
Podziały jednego powtórzenia (seeda) na indeksach wierszy:
- `folds >= 2`: `StratifiedKFold` (gdy `stratified`) albo `KFold`, oba z
  `shuffle=True, random_state=seed`; każdy indeks jest w teście dokładnie raz,
  `fold` = 0..folds−1;
- `folds = 0`: jeden `train_test_split(test_size, random_state=seed, stratify=y if stratified)`,
  `fold = 0`.

`test_idx` jest permutowane generatorem `default_rng([seed, fold])`: `KFold` zwraca
indeksy posortowane, a scenariusz online bierze pierwsze `n_online` próbek, więc bez
permutacji testowałby zawsze początek pliku. Wynik jest deterministyczny dla
(`y`, `seed`, `folds`).

## val_split
```python
def val_split(train_idx, y, val_size, test_size, seed, stratified=False) -> (fit_idx, val_idx)
```
Zbiór walidacyjny z części uczącej: `val_size` to udział **całego** zbioru, więc z części
uczącej odkłada się `val_size / (1 − test_size)` (`train_test_split`, `random_state=seed`,
stratyfikacja po `y[train_idx]`, gdy `stratified`).

## base_estimator
```python
def base_estimator(model, seed=None, class_weight=None) -> ClassifierMixin
```
Model bazowy członka baggingu z nazwy (`BAGGING_MODEL`): `"bagging_lr"` →
`LogisticRegression(max_iter=1000, class_weight=class_weight)`, `"bagging_linsvc"` →
`LinearSVC(class_weight=class_weight)`, `"bagging_mlp<N>[x<M>...]"` →
`MLPClassifier(hidden_layer_sizes=(N, M, ...), max_iter=500, early_stopping=True,
batch_size=512, random_state=seed)`. `early_stopping` odkłada stratyfikowane 10% próbki członka na walidację
(każda klasa potrzebuje w niej co najmniej 2 próbek) i działa tylko z solverem `adam`
(domyślny) / `sgd`; `batch_size = 512` (domyślnie 200) skraca trening, bo przy małej sieci
krok adama to głównie narzut Pythona; uzasadnienie: [[Decyzje projektowe#Bagging w celu zgodności (2026-12-17)]].
`class_weight`: `None` albo `"balanced"` (`BAGGING_CLASS_WEIGHTS`). Nieznana nazwa, warstwa
o rozmiarze 0, inna wartość `class_weight` (np. `"balanced_subsample"`) albo sieć z wagami
(`MLPClassifier` nie ma `class_weight`) → `ValueError`. Tej funkcji używa też walidacja
configu ([[config#_model]], [[config#_check_ensembles]]), więc reguła nazw i dozwolonych wag
jest w jednym miejscu.

## train_forest
```python
def train_forest(X_train, y_train, n_trees, max_depth=None, seed=None, task="classification",
                 class_weight=None, model=None, bag_max_features=None)
    -> Forest | BaggingClassifier
```
0. `model` inny niż `None`: tylko klasyfikacja bez `max_depth` (inaczej `ValueError`);
   `BaggingClassifier(make_pipeline(StandardScaler(), base_estimator(model, seed,
   class_weight)), n_estimators=n_trees, max_features=bag_max_features, random_state=seed,
   n_jobs=-1)` (`bag_max_features = None` → `BAG_MAX_FEATURES`), potem `fit`
   i `set_params(n_jobs=None)` jak w punkcie 3. Każdy członek dostaje próbkę bootstrapową,
   własny podzbiór cech (`estimators_features_`) i własne ziarno (bagging nadpisuje
   `random_state` modeli w potoku).
1. Sprawdza `task`; `class_weight` w regresji → `ValueError`.
2. `RandomForestClassifier` (z `class_weight`: `None`, `"balanced"`,
   `"balanced_subsample"`) albo `RandomForestRegressor` z `n_estimators=n_trees`,
   `max_depth`, `random_state=seed`, `n_jobs=-1` (trening równoległy).
3. Po treningu `set_params(n_jobs=None)` — **predykcja w jednym wątku**, gdyby las był
   używany bezpośrednio (`rf.predict`); metody benchmarku, także `rf_sklearn`, odpytują
   drzewa po kolei przez `FastTree`.

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### train_forest

Las jest uczony na wszystkich rdzeniach (`n_jobs=-1`), a potem przestawiany na
`n_jobs=None`. Dzięki temu `rf.predict` działa w jednym wątku i porównanie czasu
z metodami, które odpytują drzewa po kolei, jest uczciwe. Od 2026-12-02 `rf_sklearn` nie
woła już `rf.predict` (soft voting na `FastTree`, [[reference#SklearnRF]]), ale ustawienie
zostaje dla kodu, który używa lasu bezpośrednio.

### Bagging

`StandardScaler` w każdym członku, bo modele liniowe i sieci (w przeciwieństwie do drzew)
zależą od skali cech, a skaler uczy się na tej samej próbce co model, więc nic nie wycieka
z danych testowych. `bag_max_features < 1` jest celowe: przy wszystkich cechach członkowie
baggingu modelu liniowego zgadzają się na ~95% próbek, więc wczesne zatrzymanie nie
miałoby czego mierzyć (uzasadnienie: [[Decyzje projektowe]]).

Wagi klas (`class_weight = "balanced"`) trafiają do modelu bazowego, nie do
`BaggingClassifier` (ten ich nie ma). Potok nie deklaruje `sample_weight` w `fit`, więc
bagging uczy członka na wierszach próbki bootstrapowej (z powtórzeniami), a model liczy wagi
z liczności klas w tej próbce: to odpowiednik `"balanced_subsample"` lasu, dlatego tej
wartości przy baggingu nie ma. Sprawdzone 2026-12-17: każdy członek ma te same współczynniki
co `clone(członek).fit(X[estimators_samples_][:, estimators_features_])`.
