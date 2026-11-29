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

## FullVoting
Nazwa: `full_voting`. Hard voting wszystkich drzew — dziedziczy całą logikę z
[[base#FixedVoting]] (`voters` = wszystkie drzewa). To główne odniesienie: metody wczesnego
stopu obiecują zgodność właśnie z nim (z prawdopodobieństwem `pi`).

Regresyjne odpowiedniki: [[regression#SklearnRFReg]], [[regression#FullAveraging]].
