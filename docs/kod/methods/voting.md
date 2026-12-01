---
tags: [moduł, methods, odniesienie]
źródło: src/methods/voting.py
aliases: [voting.py]
---

# voting — `src/methods/voting.py`

> Opis: [[Przegląd metod#Metody odniesienia]]

Metody odniesienia dla klasyfikacji: pełny las bez przyspieszania. Ich wyniki są punktem
odniesienia dla `agree_*` i `speedup_vs_*` w [[metrics]].

## SklearnRF
Nazwa: `rf_sklearn`. Oryginalne `rf.predict` — **soft voting** (średnia prawdopodobieństw
drzew), więc może się różnić od hard votingu.

### SklearnRF.predict_batch
`y = rf.predict(X)`, `n_used = T` dla każdej próbki.

### SklearnRF.predict_one
`rf.predict(x)[0]`, `T`. Uwaga: `rf.predict` ma narzut walidacji sklearn przy każdym
wywołaniu, co widać w scenariuszu `online`.

### SklearnRF.predict_votes_batch / predict_votes_one
To samo co `rf.predict` — `classes[argmax(rf.predict_proba(X))]`, `n_used = T` — razem
z `rf.predict_proba` w miejscu głosów ([[base#predict_votes_batch]]). Benchmark mierzy
właśnie to wywołanie ([[forest_methods#run]]); `rf.predict` liczy w środku to samo
`predict_proba`, więc mierzony czas się nie zmienia.

### SklearnRF.proba_from_votes
Zwraca `votes` bez zmian: `predict_proba` to już rozkład (średnia prawdopodobieństw drzew),
a nie liczby głosów do podzielenia przez `n_used`.

## FullVoting
Nazwa: `full_voting`. Hard voting wszystkich drzew — dziedziczy całą logikę z
[[base#FixedVoting]] (`voters` = wszystkie drzewa). To główne odniesienie: metody wczesnego
stopu obiecują zgodność właśnie z nim (z prawdopodobieństwem `pi`).

Regresyjne odpowiedniki: [[regression#SklearnRFReg]], [[regression#FullAveraging]].
