---
tags: [index]
aliases: [Cheatsheet]
---

# Ściąga

| Chcę… | Zrób |
|---|---|
| uruchomić benchmark | `python -m benchmark` (z katalogu głównego) |
| uruchomić inny config | `python -m benchmark configs/agreement/binary/all.toml` |
| szybko sprawdzić, czy wszystko się liczy | `python -m benchmark configs/check/binary.toml` |
| porównać las z wagami klas i bez | `class_weight = ["none", "balanced"]` w `[forest.per_dataset.<zbiór>]` ([[Konfiguracja#Zasady]]) |
| dopisać metodę bez liczenia reszty od nowa | `python -m benchmark <config> --resume` (albo `skip_existing = true`) |
| zmienić zbiory / las / metody | edytuj `config.toml` ([[Konfiguracja]]) |
| nową tablicę IB | `from quick_inference import generate_table; generate_table(T, l, pi)` |
| badać zbiory z 4+ klasami | `multiclass = 2` (albo `3`) w blokach `ib_pruning`, `hyper`, `own` |
| uruchomić regresję | `task = "regression"`, `datasets = ["generated/regression"]`, `out_file = "results/regression.parquet"` |
| sprawdzić, czy metody dotrzymują `pi` | `python -m analysis2.binary_analysis` (z katalogu głównego): `S4_pi_target.csv`, `S4_sensitivity.csv` ([[binary_analysis]]) |
| porównać metody uczciwie | kilka `pi` / `k` na metodę, potem koszt przy tej samej zgodności |
| zobaczyć, ile drzew trzeba | `wr` w `T2_main.csv` analizy; rozkład w kolumnie `n_used` pliku wyników |
| wczytać wyniki | `from benchmark.storage import read_results, iter_runs` ([[Badania#Analiza interaktywna]]) |
| pełna analiza z testami | `python -m analysis2.binary_analysis` (też `multiclass_analysis`, `regression_analysis`) |
| zachować wynik powtórzenia z tymi samymi ustawieniami | inny `out_file`; inne ustawienia dopisują się same |
| odtworzyć zbiory | `python -m data_generate.generate` (seed z `config.toml`), `python -m data_generate.download` |
| uruchomić testy | `pytest` ([[Testy]]) |
| dodać metodę | [[Dodawanie metody]] |
