---
tags: [moduł, methods, odniesienie]
źródło: src/quick_inference/reference.py
aliases: [reference.py, voting]
---

# reference — `src/quick_inference/reference.py`

> Opis: [[Przegląd metod#Metody odniesienia]]

Metody odniesienia dla klasyfikacji i regresji: pełny las bez przyspieszania. Ich wyniki są punktem
odniesienia dla zgodności i przyspieszenia w `analysis2` ([[common]]).

## mean_proba
```python
def mean_proba(trees: list[FastTree], X) -> FloatArray   # (n, l)
```
Średnia prawdopodobieństw klas drzew (`FastTree.predict_proba`, soft voting): suma po
drzewach w kolejności `rf.estimators_`, potem podział przez ich liczbę. To ta sama
arytmetyka co `RandomForestClassifier.predict_proba` (akumulacja drzewo po drzewie i `/= T`),
więc wynik jest identyczny z `rf.predict_proba`.

## SklearnRF
Nazwa: `rf_sklearn`. Predykcja lasu ze scikit-learn, czyli `rf.predict` — **soft voting**
(średnia prawdopodobieństw drzew), więc może się różnić od hard votingu.

Od 2026-12-02 liczona przez [[#mean_proba]] na `FastTree`, a nie przez `rf.predict_proba`.
Wynik jest ten sam (test: `rf.predict`, `rf.predict_proba`), ale bez walidacji wejścia
i joblib scikit-learn. Przy jednej próbce ten narzut był ok. 10× większy od samego
głosowania (501 drzew, `max_depth = 5`: 12,8 ms zamiast 1,4 ms na próbkę; w batchu
0,060 s wobec 0,054 s dla 4000 próbek), więc `speedup_vs_rf` w scenariuszu `online`
mierzył głównie wywołanie scikit-learn. Teraz porównuje reguły głosowania przy tej samej
implementacji drzew.

### SklearnRF._fit
[[base#ClassificationMethod._require_trees]]: na baggingu (członkowie [[trees#FastNet]] bez
rozkładów klas) `ValueError`.

### SklearnRF._votes_batch / _votes_one
W miejscu głosów rozkład z [[#mean_proba]], `n_used = T`
([[base#_votes_batch / _votes_one]]), więc predykcja `classes[argmax]` to `rf.predict`.
Benchmark mierzy `predict_votes_*` ([[measure#ForestMethods.run]]).

### SklearnRF.proba_from_votes
Zwraca `votes` bez zmian: średnia prawdopodobieństw drzew to już rozkład, a nie liczby
głosów do podzielenia przez `n_used`.

## FullVoting
Nazwa: `full_voting`. Hard voting wszystkich drzew — dziedziczy całą logikę z
[[base#FixedVoting]] (`voters` = wszystkie drzewa). To główne odniesienie: metody wczesnego
stopu obiecują zgodność właśnie z nim (z prawdopodobieństwem `pi`).

Regresyjne odpowiedniki: [[reference#SklearnRFReg]], [[reference#FullAveraging]].

## FullAveraging
Nazwa `full_averaging`: średnia wyjść wszystkich drzew liczona drzewo po drzewie
(regresyjny odpowiednik [[#FullVoting]]).

## SklearnRFReg
Nazwa `rf_sklearn`: predykcja lasu ze scikit-learn (`rf.predict`), `n_used = T`. Podklasa
[[#FullAveraging]]: `rf.predict` lasu regresyjnego to ta sama średnia wyjść drzew (suma
w kolejności `rf.estimators_`, potem podział przez `T`), więc wynik jest identyczny. Od
2026-12-02 liczona na `FastRegTree` zamiast przez `rf.predict`, z tego samego powodu co
[[#SklearnRF]]: walidacja i joblib scikit-learn dominowały czas w scenariuszu
`online`. `method_type` zostaje `rf_sklearn` ([[registry#method_type]]).
