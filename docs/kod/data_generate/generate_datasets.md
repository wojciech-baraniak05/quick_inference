---
tags: [moduł, dane]
źródło: src/data_generate/generate_datasets.py
aliases: [generate_datasets.py]
---

# generate_datasets — `src/data_generate/generate_datasets.py`

Generuje syntetyczne zbiory `.parquet` do `data/generated/{binary,multiclass,regression}/`.
Format: kolumny `f0, f1, …` i `target` (czyta je [[data#load_dataset]]). Seed z
[[config]] (`SEED`); `sys.path` jest uzupełniany o `src/`, żeby zadziałał `import config`.

## main
```python
def main() -> None
```
1. Definicje zbiorów (słowniki argumentów generatorów scikit-learn):
   - `BINARY` — `make_classification`, 2 klasy: małe / duże, niezbalansowane, rzadkie
     zdarzenia, dużo cech, zaszumione etykiety (`flip_y`), trudne nieliniowe
     (`n_clusters_per_class`), współliniowe nieskalowane, z outlierami,
   - `MULTICLASS` — analogiczne dla 3–20 klas,
   - `REGRESSION` — `make_regression` (liniowe; `effective_rank` daje współliniowość),
   - `NONLINEAR_REGRESSION` — `make_friedman1` (nieliniowa zależność od 5 pierwszych cech).
2. `GENERATORS` łączy generator, zbiory i podfolder.
3. `OUTLIERS` — dla wybranych zbiorów 2% wierszy dostaje szum normalny o odchyleniu
   `10 × std` cechy.
4. Dla każdego zbioru: generacja z `random_state=SEED`, ewentualne outliery, zapis
   `.parquet` i wydruk rozmiaru / liczby klas.
