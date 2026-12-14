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
| sprawdzić, czy metody dotrzymują `pi` | `python -m analysis.summary` (z katalogu głównego): `agree_full` i lista przebiegów z `agree_full < pi` |
| porównać metody uczciwie | kilka `pi` / `k` na metodę, potem koszt przy tej samej zgodności ([[tradeoff]]) |
| zobaczyć, ile drzew trzeba | `trees_mean`, `trees_frac`; rozkład w kolumnie `n_used` pliku wyników |
| wczytać wyniki | `from metrics import compute_metrics; compute_metrics(pd.read_parquet(f))` z katalogu `analysis/` ([[Badania#Analiza interaktywna]]) |
| raport z dokumentu wymagań | `python -m analysis.report <pliki> --target 0.98` |
| zachować wynik powtórzenia z tymi samymi ustawieniami | inny `out_file`; inne ustawienia dopisują się same |
| odtworzyć zbiory | `python -m data_generate.generate` (seed z `config.toml`), `python -m data_generate.download` |
| znaleźć najlepsze hiperparametry lasu | `python -m tuning configs/tuning/binary.toml` → `data/results/tuning/binary.csv` ([[tuning]]) |
| uruchomić testy | `pytest` ([[Testy]]) |
| dodać metodę | [[Dodawanie metody]] |
