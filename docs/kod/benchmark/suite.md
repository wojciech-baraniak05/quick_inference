---
tags: [moduł, benchmark, zapis]
źródło: src/quick_inference/benchmark/suite.py
aliases: [suite.py, BenchmarkSuite]
---

# suite — `src/quick_inference/benchmark/suite.py`

`BenchmarkSuite` zapisuje każdy benchmark **od razu po policzeniu** jako mały plik części
obok pliku wyników (`<out_file>.parts/000000.parquet`, ...), więc przerwany benchmark nie
traci gotowych przebiegów. Na końcu [[#save]] scala części z plikiem wyników **jednym**
odczytem i zapisem. Wyników nie trzyma w pamięci.

## BenchmarkSuite

### BenchmarkSuite — konstruktor
```python
BenchmarkSuite(out_file)
```
`out_file` jako `Path`, katalog części `parts_dir = <out_file>.parts`, licznik
`n_runs = 0`, lista `_unsaved` przebiegów, których części nie udało się zapisać. Jeśli
w `parts_dir` zostały części po przerwanym przebiegu, od razu je scala ([[#save]]),
z komunikatem.

### parts
```python
def parts() -> list[Path]
```
Zapisane, jeszcze nie scalone części, w kolejności dodania (nazwy z numerem
zapisanym zerami z przodu).

### add
```python
def add(b: Benchmark) -> Self
```
1. [[runner#to_frame]] → do `_unsaved`, `n_runs += 1`.
2. Zapis zaległych ramek jako kolejnych części (numer po ostatniej istniejącej części,
   przez plik tymczasowy i podmianę). `OSError` **nie przerywa** benchmarku: komunikat,
   a przebieg czeka do następnego `add()` albo `save()`.

### save
```python
def save() -> Path
```
Zapisuje zaległe ramki jako części, potem [[storage#store_runs]] ze wszystkimi częściami
naraz i usuwa części (oraz pusty katalog). Gdy scalanie się nie uda (np. plik wyników
otwarty w innym programie), błąd przechodzi dalej, a części zostają: scali je następne
`save()` albo następne uruchomienie z tym samym `out_file`. Zwraca ścieżkę pliku.

### `__len__`
Liczba dodanych przebiegów (`n_runs`).

## Szczegóły implementacji

Uzasadnienia, konwencje i nieoczywiste miejsca kodu.

### Dlaczego części, a nie dopisywanie do pliku po każdym przebiegu

- Wcześniej każde `add()` wołało `store_runs`: odczyt całego pliku wyników, porównanie
  tożsamości wiersz po wierszu i zapis od nowa. Pliki z `y_proba` mają setki MB
  (`regression_full.parquet` ok. 520 MB), więc koszt rósł kwadratowo z liczbą przebiegów.
- Teraz po przebiegu zapisywana jest tylko jego ramka (kilka MB), a plik wyników jest
  czytany i zapisywany raz, na końcu.
- Kolejność części = kolejność dodania, a `store_runs` przy kilku ramkach o tej samej
  tożsamości bierze późniejszą, więc wynik jest taki sam jak przy dopisywaniu po kolei.
- Analiza (`analysis/`) czyta tylko plik wyników; przebiegi w częściach (przerwany
  benchmark) widać w nim dopiero po scaleniu.

### Wznawianie

`BenchmarkSuite` niczego nie pomija. Pomijanie już policzonych metod robi [[run#todo_methods]]
z `--resume` (albo `skip_existing = true`) na podstawie [[storage#StoredRuns]], po scaleniu
części przerwanego przebiegu w konstruktorze.
