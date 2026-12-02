---
tags: [index]
aliases: [Cheatsheet]
---

# Ściąga

| Chcę… | Zrób |
|---|---|
| uruchomić benchmark | `python -m quick_inference.benchmark` (z dowolnego katalogu) |
| uruchomić inny config | `python -m quick_inference.benchmark configs/binary_config_main.toml` |
| dopisać metodę bez liczenia reszty od nowa | `python -m quick_inference.benchmark <config> --resume` (albo `skip_existing = true`) |
| zmienić zbiory / las / metody | edytuj `config.toml` ([[Konfiguracja]]) |
| nową tablicę IB | `from quick_inference.methods import generate_table; generate_table(T, l, pi)` |
| badać zbiory z 4+ klasami | `multiclass = 2` (albo `3`) w blokach `ib_pruning`, `hyper`, `own` |
| uruchomić regresję | `task = "regression"`, `datasets = ["generated/regression"]`, `out_file = "results/regression.parquet"` |
| sprawdzić, czy metody dotrzymują `pi` | `python analysis/summary.py` (z katalogu głównego): `agree_full` i lista przebiegów z `agree_full < pi` |
| porównać metody uczciwie | kilka `pi` / `k` na metodę, potem koszt przy tej samej zgodności ([[tradeoff]]) |
| zobaczyć, ile drzew trzeba | `trees_mean`, `trees_frac`; rozkład w kolumnie `n_used` pliku wyników |
| wczytać wyniki | `from metrics import compute_metrics; compute_metrics(pd.read_parquet(f))` z katalogu `analysis/` ([[Badania#Analiza interaktywna]]) |
| raport z dokumentu wymagań | `python analysis/report.py <pliki> --target 0.98` |
| zachować wynik powtórzenia z tymi samymi ustawieniami | inny `out_file`; inne ustawienia dopisują się same |
| odtworzyć zbiory | `python -m quick_inference.datasets.generate` (seed z `config.toml`), `python -m quick_inference.datasets.download` |
| uruchomić testy | `pytest` ([[Testy]]) |
| dodać metodę | [[Dodawanie metody]] |
