---
tags: [rozszerzanie, methods]
aliases: [Nowa metoda, Własna metoda]
---

# Dodawanie własnej metody

## 1. Klasa metody

Utwórz moduł w `src/quick_inference/`, np. `moja.py`, z podklasą
[[base#ClassificationMethod]] (regresja: [[base#RegressionMethod]]):

```python
import numpy as np
from .base import ClassificationMethod

class FirstK(ClassificationMethod):
    """Głosowanie tylko k pierwszych drzew (prosty baseline)."""

    def __init__(self, k: int = 50, name: str | None = None) -> None:
        self.k = k                                 # parametry przed super().__init__,
        super().__init__(name)                     # bo name=None woła _default_name()

    def _default_name(self) -> str:
        return f"FIRST_k{self.k}"

    def _votes_batch(self, X):                     # X: float32, kształt już sprawdzony
        votes = np.zeros((len(X), self.l), dtype=int)
        rows = np.arange(len(X))
        for tree in self.trees[: self.k]:          # self.trees to lista FastTree
            votes[rows, tree.predict(X)] += 1      # indeks klasy, nie etykieta!
        return votes, np.full(len(X), min(self.k, self.T))

    def _votes_one(self, x):                       # x: jedna próbka (1, n_cech)
        votes, n_used = self._votes_batch(x)
        return votes[0], int(n_used[0])
```

**Kontrakt.** Podklasa [[base#ClassificationMethod]] podaje tylko dwa haki:
`_votes_batch(X) -> (votes (n, l), n_used (n,))` i `_votes_one(x) -> (votes (l,), n_used)`,
gdzie `n_used` to liczba odpytanych drzew, a `votes` głosy tych drzew (albo, przy soft
votingu, sumy ich prawdopodobieństw). Klasa bazowa robi z nich wszystko, czego używa
benchmark: `predict_batch(X) -> (y_pred, n_used)`, `predict_one(x) -> (y, n_used)`
(predykcja = etykieta argmax głosów), `predict_votes_*` (mierzone w klasyfikacji) i rozkład
głosów `predict_proba_*` (`votes / n_used`; inny rozkład: nadpisz `proba_from_votes`, jak
[[reference#SklearnRF]]). Haki dostają cechy już po [[base#_X32]] (`float32`, sprawdzony
kształt). Regresja analogicznie: [[base#RegressionMethod]] i haki `_mean_batch` /
`_mean_one` zwracające średnią wyjść odpytanych drzew.

`fit(rf, X_train=None, y_train=None, X_val=None, y_val=None)` z klasy bazowej ustawia
`self.trees` (lista [[trees#FastTree]] — **nie** estymatory scikit-learn; `tree.predict`
zwraca indeksy klas), `self.classes`, `self.T`, `self.l`, a potem woła `_fit(data)`.
`fit` się nie nadpisuje; jeśli metoda potrzebuje przygotowania pod konkretny las, nadpisz
`_fit(data)` (wołając najpierw `super()._fit(data)`). Dane uczące i zbiór walidacyjny
(`None` przy `val_size = 0`) bierz przez [[base#FitData]], np.
`X_train = data.train(self.name, "my calibration")`: brak danych daje wtedy ten sam
komunikat co w pozostałych metodach.

**Skróty.**
- Metoda z wczesnym stopem: dziedzicz po [[base#SequentialPruning]] i podaj tylko
  `_stop_batch(votes) -> maska (n,)` (opcjonalnie szybsze `_stop_one`). Pętle batch /
  online i kolejność drzew (`order`, `seed`) są gotowe.
- Metoda głosująca stałą listą drzew (jak przykład wyżej): dziedzicz po
  [[base#FixedVoting]] i w `fit` ustaw `self.voters`.
- Metoda z poziomem ufności: ustaw atrybut `pi`, wtedy podsumowanie sprawdza
  `agree_full ≥ pi`.
- Opcja, która ma zmieniać domyślną nazwę: dopisz ją do `SUFFIXES` klasy
  (`{"opcja": {"domyślna": "", "inna": "_inna"}}`, [[base#SUFFIXES]]) i dołącz
  `self._suffix("opcja")` w `_default_name`; `base.py` się nie zmienia.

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
