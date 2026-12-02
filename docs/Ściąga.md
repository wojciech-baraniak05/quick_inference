---
tags: [index]
aliases: [Cheatsheet]
---

# Ściąga

| Chcę… | Zrób |
|---|---|
| uruchomić benchmark | `cd src`, `python testing.py` |
| uruchomić inny config | `python testing.py ../configs/binary_config_main.toml` albo zmienna `QI_CONFIG` |
| dopisać metodę bez liczenia reszty od nowa | `python testing.py <config> --resume` (albo `skip_existing = true`) |
| zmienić zbiory / las / metody | edytuj `config.toml` ([[Konfiguracja]]) |
| nową tablicę IB | `from methods import generate_table; generate_table(T, l, pi)` (z `src/`) |
| badać zbiory z 4+ klasami | `multiclass = 2` (albo `3`) w blokach `ib_pruning`, `hyper`, `own` |
| uruchomić regresję | `task = "regression"`, `datasets = ["generated/regression"]`, `out_file = "results/regression.parquet"` |
| sprawdzić, czy metody dotrzymują `pi` | `python analysis/summary.py` (z katalogu głównego): `agree_full` i lista przebiegów z `agree_full < pi` |
| porównać metody uczciwie | kilka `pi` / `k` na metodę, potem koszt przy tej samej zgodności ([[tradeoff]]) |
| zobaczyć, ile drzew trzeba | `trees_mean`, `trees_frac`; rozkład w kolumnie `n_used` pliku wyników |
| wczytać wyniki | `from metrics import compute_metrics; compute_metrics(pd.read_parquet(f))` z `analysis/` na `sys.path` ([[Badania#Analiza interaktywna]]) |
| raport z dokumentu wymagań | `python analysis/report.py <pliki> --target 0.98` |
| zachować wynik powtórzenia z tymi samymi ustawieniami | inny `out_file`; inne ustawienia dopisują się same |
| odtworzyć zbiory | `python src/data_generate/generate_datasets.py` (seed z `config.toml`), `python src/data_generate/data_download_real.py` |
| uruchomić testy | `pytest` ([[Testy]]) |
| dodać metodę | [[Dodawanie metody]] |
