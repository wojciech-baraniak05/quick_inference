---
tags: [moduł, methods, rdzeń]
źródło: src/quick_inference/memo.py
aliases: [memo.py]
---

# memo — `src/quick_inference/memo.py`

Wyniki pośrednie liczone raz na las i wspólne dla jego metod: predykcje out-of-bag,
tablice progów, ranking drzew, ścieżki kalibracji.

## Funkcje

### forest_memo
```python
def forest_memo(rf, key, compute) -> V
```
Wynik `compute()` liczony **raz na las i klucz**, wspólny dla wszystkich metod tego lasu.
Słownik per las w `WeakKeyDictionary` (jak [[trees#_fast_trees]]): wpis znika razem z lasem,
a po ponownym uczeniu (nowe `rf.estimators_`) liczony jest od nowa. Klucz musi zawierać
wszystko, od czego wynik zależy poza samym lasem — dane przez [[#array_key]]. Wynik jest
oznaczany [[#readonly]], więc metoda nie może po cichu zmienić go innym metodom (próba
zapisu kończy się `ValueError`).

Korzystają z niej: predykcje out-of-bag ([[calib_data#oob_predictions]]) i na zbiorze
walidacyjnym ([[calib_data#Zbiór walidacyjny]]), ranking drzew MARGIN ([[margin#RankedVoting]]), tablice
progów HYPER / OWN ([[hyper#Hyper]]), ścieżki i poziom `pi_adj` metod regresyjnych
([[regression#SequentialRegression]], [[own_regression]]).

### array_key
```python
def array_key(*arrays) -> tuple
```
Odcisk tablic do klucza [[#forest_memo]]: dla każdej kształt, typ i skrót `blake2b`
(16 bajtów) jej bajtów. Dwie tablice o tej samej zawartości dają ten sam klucz, więc
klucz nie zależy od tożsamości obiektu.

### readonly
```python
def readonly(value) -> value
```
Ustawia `writeable = False` dla tablic numpy w `value` (także w krotkach i listach).
