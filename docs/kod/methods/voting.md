---
tags: [moduł, methods, odniesienie]
źródło: src/quick_inference/methods/voting.py
aliases: [voting.py]
---

# voting — `src/quick_inference/methods/voting.py`

> Opis: [[Przegląd metod#Metody odniesienia]]

Metody odniesienia dla klasyfikacji: pełny las bez przyspieszania. Ich wyniki są punktem
odniesienia dla `agree_*` i `speedup_vs_*` w [[metrics]].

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

### SklearnRF.predict_votes_batch / predict_votes_one
`classes[argmax(mean_proba(X))]`, `n_used = T`, a w miejscu głosów rozkład z
[[#mean_proba]] ([[base#predict_votes_batch]]). Benchmark mierzy właśnie to wywołanie
([[runner#ForestMethods.run]]). `predict_batch` / `predict_one` odrzucają rozkład.

### SklearnRF.proba_from_votes
Zwraca `votes` bez zmian: średnia prawdopodobieństw drzew to już rozkład, a nie liczby
głosów do podzielenia przez `n_used`.

## FullVoting
Nazwa: `full_voting`. Hard voting wszystkich drzew — dziedziczy całą logikę z
[[base#FixedVoting]] (`voters` = wszystkie drzewa). To główne odniesienie: metody wczesnego
stopu obiecują zgodność właśnie z nim (z prawdopodobieństwem `pi`).

Regresyjne odpowiedniki: [[regression#SklearnRFReg]], [[regression#FullAveraging]].
