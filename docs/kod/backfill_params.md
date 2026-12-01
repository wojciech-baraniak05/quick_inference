---
tags: [moduł, skrypt, zapis]
źródło: src/backfill_params.py
aliases: [backfill_params.py]
---

# backfill_params — `src/backfill_params.py`

Jednorazowe uzupełnienie kolumn `method_type` i `params` ([[Formaty danych#Plik wyników]])
w plikach wyników zapisanych przed ich wprowadzeniem. Uruchomienie z `src/`:

```powershell
python backfill_params.py ../data/results/binary_params.parquet --dry-run
python backfill_params.py ../data/results/binary_params.parquet
```

Kod wyjścia 1, gdy po uzupełnieniu zostają wiersze bez `params`.

`--rev COMMIT`: configi z tego commita zamiast z `git_rev` wierszy — gdy przebieg szedł
z niezacommitowanego configu, który trafił do repozytorium w późniejszym commicie (np.
`multiclass_params.parquet` liczony z `multiclass = "pair"`, zacommitowany w `8e9f4b7`,
a potem zmieniony na `multiclass = 2`).

## Działanie
1. Wiersze bez `params` dzielone są według (`config`, `git_rev`, `task`).
2. [[#read_config]]: plik konfiguracji z kolumny `config` w wersji z commita `git_rev`
   (`git show`), a gdy commit jest niedostępny — plik z katalogu roboczego, z adnotacją, że
   mógł się od tamtej pory zmienić. Przy `git_rev` z `-dirty` brany jest commit (bez
   niezacommitowanych wtedy zmian), też z adnotacją.
3. [[#methods_by_name]]: metody z bloków `[[methods]]` tego zadania (plus `rf_sklearn`)
   budowane obecnym kodem ([[registry#build_method]]); bloki, których kod już nie zbuduje,
   są wypisywane. Metody z nazwą domyślną są też dopasowywane pod nazwami ze starszych wersji
   kodu ([[#legacy_names]]).
4. Dopasowanie po nazwie metody → [[registry#method_type]] i
   [[base#method_params / params_json]]. Niedopasowane wiersze zostają puste i są wypisywane.
5. Zapis przez plik tymczasowy i podmianę (jak [[storage#store_runs]]); `--dry-run` tylko
   raportuje. Wiersze, które już mają `params`, się nie zmieniają.

Config parsowany jest bezpośrednio (`tomllib`), bez modułu [[config]] (ten czyta
`QI_CONFIG` przy imporcie).

## read_config
```python
def read_config(config, git_rev) -> (dict | None, źródło)
```

## legacy_names
```python
def legacy_names(method) -> list[str]
```
Dawne domyślne nazwy metody: przed `031242c` `multiclass = "pair"` dawał przyrostek
`_pair`, dziś `_top2` (jak `multiclass = 2`).

## methods_by_name
```python
def methods_by_name(config, task) -> ({nazwa: metoda}, błędy)
```

## backfill
```python
def backfill(table) -> (tabela, komunikaty)
```
