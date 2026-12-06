---
tags: [rozszerzanie, methods]
aliases: [Nowa metoda, Własna metoda]
---

# Dodawanie własnej metody

## 1. Klasa metody

Utwórz moduł w `src/quick_inference/`, np. `moja.py`, z podklasą [[base#InferenceMethod]]:

```python
import numpy as np
from .base import InferenceMethod

class FirstK(InferenceMethod):
    """Głosowanie tylko k pierwszych drzew (prosty baseline)."""

    def __init__(self, k: int = 50, name: str | None = None) -> None:
        self.k = k                                 # parametry przed super().__init__,
        super().__init__(name)                     # bo name=None woła _default_name()

    def _default_name(self) -> str:
        return f"FIRST_k{self.k}"

    def _votes(self, X):
        X = self._X32(X)                           # float32 + kontrola kształtu, raz
        votes = np.zeros((len(X), self.l), dtype=int)
        rows = np.arange(len(X))
        for tree in self.trees[: self.k]:          # self.trees to lista FastTree
            votes[rows, tree.predict(X)] += 1      # indeks klasy, nie etykieta!
        return votes

    def predict_batch(self, X):
        votes = self._votes(X)
        return self.classes[votes.argmax(axis=1)], votes.sum(axis=1)

    def predict_one(self, x):
        y, n = self.predict_batch(x)
        return y[0], n[0]

    # rozkład głosów odpytanych drzew: benchmark woła je przy save_proba = true
    def predict_proba_batch(self, X):
        votes = self._votes(X)
        return votes / votes.sum(axis=1, keepdims=True)

    def predict_proba_one(self, x):
        return self.predict_proba_batch(x)[0]
```

**Kontrakt.** `predict_batch(X) -> (y_pred, n_used)` i `predict_one(x) -> (y, n_used)`,
gdzie `n_used` to liczba odpytanych drzew. W klasyfikacji przy `benchmark.save_proba = true`
(domyślnie) benchmark woła też `predict_proba_batch(X) -> (n, l)` i
`predict_proba_one(x) -> (l,)`: rozkład głosów odpytanych drzew, liczony poza pomiarem
czasu; jego argmax musi być równy predykcji (inaczej `RuntimeError`,
[[measure#ForestMethods.run]]). Bez tych metod `InferenceMethod` zgłasza `NotImplementedError`,
więc podklasa `InferenceMethod` musi je dopisać albo przebieg ustawić `save_proba = false`;
`FixedVoting` i `SequentialPruning` mają je gotowe. `fit(rf, X_train=None, y_train=None, X_val=None,
y_val=None)` z klasy bazowej ustawia `self.trees` (lista [[trees#FastTree]] — **nie**
estymatory scikit-learn; `tree.predict` zwraca indeksy klas), `self.classes`, `self.T`,
`self.l`. Nadpisz `fit` (wołając `super().fit(rf)`), jeśli metoda potrzebuje
przygotowania pod konkretny las; benchmark przekazuje dane uczące i zbiór walidacyjny
(`None` przy `val_size = 0`).

**Skróty.**
- Metoda z wczesnym stopem: dziedzicz po [[base#SequentialPruning]] i podaj tylko
  `_stop_batch(votes) -> maska (n,)` (opcjonalnie szybsze `_stop_one`). Pętle batch /
  online i kolejność drzew (`order`, `seed`) są gotowe.
- Metoda głosująca stałą listą drzew (jak przykład wyżej): dziedzicz po
  [[base#FixedVoting]] i w `fit` ustaw `self.voters`.
- Metoda z poziomem ufności: ustaw atrybut `pi`, wtedy podsumowanie sprawdza
  `agree_full ≥ pi`.

## 2. Rejestracja

W [[registry]] (`src/quick_inference/registry.py`):

```python
from .moja import FirstK
METHOD_TYPES = {..., "first_k": FirstK}
```

## 3. Config

```toml
[[methods]]
type = "first_k"
k = 25            # → FirstK(k=25)
```

## Bez configu

```python
from benchmark.measure import ForestMethods, measure_forest
m = ForestMethods(rf, X_train, y_train, None, None)   # X_val, y_val zamiast None dla calib="val"
m.add_method(FirstK())                                # fit; odniesienia (FullVoting(), ...) dodaj sam
rows = measure_forest(m, X_test, y_test, test_idx=range(len(y_test)), modes=["batch"],
                      n_online=0, n_repeats=1, save_proba=False)
```

## 4. Dokumentacja

Dodaj notatkę w `docs/metody/` według szablonu z [[Przegląd metod]] (W skrócie → Jak
działa → Parametry → Różnice względem oryginału → Czego się spodziewać → W kodzie)
i notatkę modułu w `docs/kod/methods/`.

## Wycofanie metody

Klasę przenieś do `src/quick_inference/archive.py` ([[archive]]), usuń ją z `METHOD_TYPES`,
`__init__.py`, configów i testów, a powód dopisz w [[Decyzje projektowe#Metody wycofane]].

## 5. Testy

Dopisz fabrykę metody do `CLASSIFICATION` (albo `REGRESSION`) w `tests/test_contract.py`:
metoda przejdzie wtedy wszystkie testy wejścia i wyjścia. Nowy klucz rejestru wymaga też
przypadku w `SPECS` (`tests/test_params.py`), a domyślna nazwa — przypadku w `NAMES`.
Do tego test z odniesieniem niezależnym od kodu (wzór z artykułu, scikit-learn, mały
przypadek policzony ręcznie), np. „predykcja = głosowanie pierwszych `n_used` drzew,
reguła spełniona w chwili stopu i niespełniona drzewo wcześniej”. Zasady: [[Testy]].
