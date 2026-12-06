"""Wspólny interfejs metod inferencji dla lasu losowego (opis: docs/kod/methods/base.md)."""
import inspect
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any, ClassVar, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from .params import check_choice
from .trees import FastRegTree, FastTree, fast_reg_trees, fast_trees, to_float32
from .types import (ORDERS, BoolArray, Features, FloatArray, Forest, IntArray, Labels, Order,
                    Prediction, Suffix, Task)


def top_votes(votes: IntArray, k: int) -> IntArray:
    """k największych liczb głosów każdego wiersza, malejąco: kolumna 0 to lider (n, k)."""
    l = votes.shape[1]
    if k < l:
        votes = -np.partition(-votes, k - 1, axis=1)[:, :k]
    return -np.sort(-votes, axis=1)


def stop_top(votes: IntArray, threshold: IntArray, k: int) -> BoolArray:
    """Reguła dla lidera i k - 1 najsilniejszych rywali: stop, gdy
    t_1 >= threshold[t_2, ..., t_k] (rywale malejąco, pozostałe klasy pominięte)."""
    if k == 2:
        t = np.partition(votes, -2, axis=1)         # dwie ostatnie kolumny: t_2, t_1
        return t[:, -1] >= threshold[t[:, -2]]
    t = top_votes(votes, k)
    return t[:, 0] >= threshold[tuple(t[:, 1:].T)]


def stop_top_one(votes: IntArray, threshold: IntArray, k: int) -> bool:
    """stop_top dla jednej próbki, votes ma kształt (l,)."""
    t = np.sort(votes)[::-1]
    return bool(t[0] >= threshold[tuple(t[1:k])])


@dataclass(frozen=True)
class FitData:
    """Dane, które fit() przekazuje do _fit: X_train, y_train - dane, na których uczono las;
    X_val, y_val - zbiór walidacyjny, którego las nie widział (calib="val"). Metoda bierze
    z nich to, czego potrzebuje, przez metody poniżej: brak danych daje jeden, ten sam
    komunikat dla wszystkich metod (kto, do czego, czego brakuje)."""

    X_train: ArrayLike | None = None
    y_train: ArrayLike | None = None
    X_val: ArrayLike | None = None
    y_val: ArrayLike | None = None

    @staticmethod
    def _missing(owner: str, purpose: str, what: str, hint: str = "") -> ValueError:
        return ValueError(f"{owner}: {purpose} needs {what} "
                          f"in fit(rf, X_train, y_train, X_val, y_val){hint}")

    def train(self, owner: str, purpose: str, hint: str = "") -> ArrayLike:
        """X_train (dane uczące lasu); hint: dopisek do komunikatu, np. alternatywa."""
        if self.X_train is None:
            raise self._missing(owner, purpose, "the forest's training data X_train", hint)
        return self.X_train

    def labelled_train(self, owner: str, purpose: str) -> tuple[ArrayLike, ArrayLike]:
        """(X_train, y_train)."""
        if self.X_train is None or self.y_train is None:
            raise self._missing(owner, purpose,
                                "the forest's labelled training data X_train, y_train")
        return self.X_train, self.y_train

    def train_target(self, owner: str, purpose: str) -> ArrayLike:
        """y_train (np. skala celu w regresji)."""
        if self.y_train is None:
            raise self._missing(owner, purpose, "y_train")
        return self.y_train

    def val(self, owner: str, purpose: str) -> ArrayLike:
        """X_val (zbiór walidacyjny)."""
        if self.X_val is None:
            raise self._missing(owner, purpose, "a validation set X_val")
        return self.X_val

    def labelled_val(self, owner: str, purpose: str) -> tuple[ArrayLike, ArrayLike]:
        """(X_val, y_val)."""
        if self.X_val is None or self.y_val is None:
            raise self._missing(owner, purpose, "a labelled validation set X_val, y_val")
        return self.X_val, self.y_val


class InferenceMethod:
    """Część wspólna metod obu zadań: nazwa, parametry konstruktora, powiązanie z lasem.
    Metody dziedziczą przez ClassificationMethod albo RegressionMethod; atrybuty bez
    wartości ustawia fit()."""

    name: str = "method"
    task: Task
    # przyrostki domyślnej nazwy: parametr -> Suffix (wartość domyślna nic nie dodaje). Każda
    # klasa podaje tylko swoje parametry; _suffix szuka parametru wzdłuż MRO
    SUFFIXES: ClassVar[dict[str, Suffix]] = {}
    pi: float | None = None     # poziom ufności; None dla metod, które go nie mają
    delta: float | None = None  # tolerancja w regresji; None dla metod, które jej nie mają
    rf: Forest
    trees: list[Any]            # FastTree (w regresji FastRegTree)
    T: int                      # liczba drzew
    n_features: int

    init_params: dict[str, Any]     # argumenty konstruktora z domyślnymi, bez name (__new__)

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        """Zapamiętuje argumenty konstruktora (z wartościami domyślnymi, bez name) w
        init_params: z nich method_params i kolumna params pliku wyników. Wiązane z sygnaturą
        __init__ klasy, więc podklasa nie musi nic robić, a nazwa metody (także nadana
        ręcznie) nie jest jedynym zapisem parametrów."""
        obj = super().__new__(cls)
        try:
            bound = inspect.signature(cls.__init__).bind(obj, *args, **kwargs)
        except TypeError:           # np. pickle woła __new__ bez argumentów
            obj.init_params = {}
            return obj
        bound.apply_defaults()
        obj.init_params = {k: v for k, v in list(bound.arguments.items())[1:]
                           if k != "name"}
        return obj

    def __init__(self, name: str | None = None) -> None:
        """Podklasy ustawiają swoje parametry przed wywołaniem, bo name=None oznacza
        nazwę z _default_name(), która z nich korzysta."""
        self.name = name if name is not None else self._default_name()

    def _default_name(self) -> str:
        """Nazwa metody, gdy konstruktor nie dostał name; podklasa składa ją z parametrów."""
        return type(self).name

    def _suffix(self, *params: str) -> str:
        """Przyrostki nazwy dla podanych parametrów, w tej kolejności (SUFFIXES)."""
        return "".join(self._suffix_of(p) for p in params)

    def _suffix_of(self, param: str) -> str:
        """Przyrostek wartości parametru z SUFFIXES najbliższej klasy w MRO, która go podaje."""
        for cls in type(self).__mro__:
            suffix = vars(cls).get("SUFFIXES", {}).get(param)
            if suffix is not None:
                value = getattr(self, param)
                return suffix(value) if callable(suffix) else suffix[value]
        raise KeyError(f"{type(self).__name__}: no name suffix for {param!r} in SUFFIXES")

    def fit(self, rf: Forest, X_train: ArrayLike | None = None,
            y_train: ArrayLike | None = None, X_val: ArrayLike | None = None,
            y_val: ArrayLike | None = None) -> Self:
        """Wiąże metodę z lasem (_bind_forest klasy zadania: sprawdza rodzaj lasu) i woła
        _fit podklasy. X_train, y_train: dane, na których uczono las; X_val, y_val: zbiór
        walidacyjny, którego las nie widział (dla metod z calib="val"). Metoda bierze z nich
        to, czego potrzebuje (FitData), reszta jest ignorowana."""
        self._bind_forest(rf)
        self._fit(FitData(X_train, y_train, X_val, y_val))
        return self

    def _bind_forest(self, rf: Forest) -> None:
        """Sprawdza rodzaj lasu i wiąże z nim metodę (ClassificationMethod, RegressionMethod)."""
        raise NotImplementedError

    def _fit(self, data: FitData) -> None:
        """Przygotowanie pod związany las (kalibracja, tablice progów); podklasa woła
        super()._fit(data) na początku. Domyślnie nic."""

    def _bind(self, rf: Forest, trees: list[Any]) -> None:
        """Wiąże metodę z lasem i jego szybkimi drzewami (_bind_forest klas zadań)."""
        self.rf = rf
        self.trees = trees
        self.T = len(trees)
        self.n_features = rf.n_features_in_

    def _X32(self, X: ArrayLike) -> Features:
        """Cechy w formacie dla self.trees. FastTree nie waliduje wejścia, więc kształt
        jest sprawdzany tutaj, raz na wywołanie predykcji."""
        X = to_float32(X)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"{self.name}: X has shape {X.shape}, "
                             f"expected (n, {self.n_features})")
        return X

    def predict_batch(self, X: ArrayLike) -> Prediction:
        """Predykcje macierzy próbek (n, n_cech): (y_pred, liczba odpytanych drzew)."""
        raise NotImplementedError

    def predict_one(self, x: ArrayLike) -> tuple[Any, int]:
        """Predykcja jednej próbki o kształcie (1, n_cech): (y, liczba odpytanych drzew)."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


class ClassificationMethod(InferenceMethod):
    """Metoda dla lasu klasyfikacyjnego. Podklasa podaje tylko _votes_batch i _votes_one:
    głosy drzew, z których bierze predykcję, i liczbę odpytanych drzew. Predykcje, głosy
    i rozkład głosów (predict_*) są liczone z nich tutaj."""

    task: Task = "classification"
    rf: RandomForestClassifier
    trees: list[FastTree]
    classes: Labels
    l: int                      # liczba klas

    def _bind_forest(self, rf: Forest) -> None:
        if not hasattr(rf, "classes_"):
            raise ValueError(f"{self.name}: classification method, "
                             f"but the forest is {type(rf).__name__}")
        self._bind(rf, fast_trees(rf))
        self.classes = rf.classes_
        self.l = len(self.classes)

    def _votes_batch(self, X: Features) -> tuple[NDArray[Any], IntArray]:
        """(głosy (n, l), liczba odpytanych drzew (n,)) dla cech po _X32. Głosy to liczby
        głosów drzew albo (soft voting) sumy lub średnie ich prawdopodobieństw klas."""
        raise NotImplementedError

    def _votes_one(self, x: Features) -> tuple[NDArray[Any], int]:
        """_votes_batch dla jednej próbki (1, n_cech): (głosy (l,), liczba drzew)."""
        raise NotImplementedError

    def predict_votes_batch(self, X: ArrayLike) -> tuple[Labels, IntArray, NDArray[Any]]:
        """(y_pred, n_used, votes) - predict_batch razem z głosami odpytanych drzew (n, l),
        z których metoda wzięła predykcję (y_pred = etykieta argmax głosów). Ten sam przebieg
        co predict_batch, więc benchmark mierzy czas tego wywołania, a rozkład
        (proba_from_votes) liczy poza pomiarem, bez drugiego przebiegu."""
        votes, n_used = self._votes_batch(self._X32(X))
        return self.classes[votes.argmax(axis=1)], n_used, votes

    def predict_votes_one(self, x: ArrayLike) -> tuple[Any, int, NDArray[Any]]:
        """predict_votes_batch dla jednej próbki (1, n_cech): (etykieta, n_used, votes (l,))."""
        votes, n_used = self._votes_one(self._X32(x))
        return self.classes[votes.argmax()], n_used, votes

    def predict_batch(self, X: ArrayLike) -> Prediction:
        y, n_used, _ = self.predict_votes_batch(X)
        return y, n_used

    def predict_one(self, x: ArrayLike) -> tuple[Any, int]:
        y, n_used, _ = self.predict_votes_one(x)
        return y, n_used

    def proba_from_votes(self, votes: NDArray[Any], n_used: ArrayLike) -> FloatArray:
        """Rozkład głosów z wyniku predict_votes_*: głosy / liczba odpytanych drzew (wiersze
        (n, l) i n_used (n,) albo jedna próbka (l,) i liczba)."""
        return votes / np.asarray(n_used)[..., None]

    def predict_proba_batch(self, X: ArrayLike) -> FloatArray:
        """Rozkład głosów drzew odpytanych dla każdej próbki, kształt (n, l), kolumny
        w kolejności self.classes; argmax wiersza to predykcja predict_batch.

        Tylko do metryk (average precision); benchmark bierze go z mierzonego wywołania
        predict_votes_batch (proba_from_votes)."""
        y, n_used, votes = self.predict_votes_batch(X)
        return self.proba_from_votes(votes, n_used)

    def predict_proba_one(self, x: ArrayLike) -> FloatArray:
        """predict_proba_batch dla jednej próbki (1, n_cech), kształt (l,). Zużywa generator
        kolejności tak samo jak predict_one."""
        y, n_used, votes = self.predict_votes_one(x)
        return self.proba_from_votes(votes, n_used)


class RegressionMethod(InferenceMethod):
    """Metoda dla lasu regresyjnego: predykcją jest średnia wyjść drzew. Podklasa podaje
    tylko _mean_batch i _mean_one."""

    task: Task = "regression"
    rf: RandomForestRegressor
    trees: list[FastRegTree]

    def _bind_forest(self, rf: Forest) -> None:
        if not isinstance(rf, RandomForestRegressor):
            raise ValueError(f"{self.name}: regression method, "
                             f"but the forest is {type(rf).__name__}")
        self._bind(rf, fast_reg_trees(rf))

    def _mean_batch(self, X: Features) -> Prediction:
        """(średnia wyjść odpytanych drzew (n,), ich liczba (n,)) dla cech po _X32."""
        raise NotImplementedError

    def _mean_one(self, x: Features) -> tuple[float, int]:
        """_mean_batch dla jednej próbki (1, n_cech)."""
        raise NotImplementedError

    def predict_batch(self, X: ArrayLike) -> Prediction:
        return self._mean_batch(self._X32(X))

    def predict_one(self, x: ArrayLike) -> tuple[Any, int]:
        return self._mean_one(self._X32(x))


def _json_value(value: Any) -> Any:
    """Wartość parametru metody w postaci dla JSON: ścieżka -> napis (posix), skalar numpy ->
    liczba Pythona, krotka -> lista; tablica (np. próg IBPruning(threshold=...)) -> None,
    bo nie jest parametrem do porównywania przebiegów."""
    if isinstance(value, PurePath):
        return value.as_posix()
    if isinstance(value, np.ndarray):
        return None
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    return value


def method_params(method: InferenceMethod) -> dict[str, Any]:
    """Wszystkie argumenty konstruktora metody (z domyślnymi, bez name) w postaci dla JSON."""
    return {k: _json_value(v) for k, v in getattr(method, "init_params", {}).items()}


def params_json(method: InferenceMethod) -> str:
    """method_params jako JSON z posortowanymi kluczami: te same parametry dają zawsze ten
    sam napis (kolumna params pliku wyników)."""
    return json.dumps(method_params(method), sort_keys=True)


class FixedVoting(ClassificationMethod):
    """Hard voting stałej listy drzew self.voters, tej samej dla każdej próbki."""

    voters: list[FastTree]

    def _fit(self, data: FitData) -> None:
        super()._fit(data)
        self.voters = self.trees

    def _votes_batch(self, X: Features) -> tuple[IntArray, IntArray]:
        votes = np.zeros((len(X), self.l), dtype=int)
        rows = np.arange(len(X))
        for tree in self.voters:
            votes[rows, tree.predict(X)] += 1
        return votes, np.full(len(votes), len(self.voters))

    def _votes_one(self, x: Features) -> tuple[IntArray, int]:
        votes = np.zeros(self.l, dtype=int)
        for tree in self.voters:
            votes[tree.predict(x)[0]] += 1
        return votes, len(self.voters)


class TreeOrder:
    """Kolejność odpytywania drzew przy wczesnym stopie (klasyfikacja i regresja):
    "fixed" - kolejność lasu, "shuffled" - jedna losowa permutacja lasu dla wszystkich
    próbek, ustalana w fit, "random" - osobna losowa kolejność dla każdej próbki.

    Klasa używająca: woła _set_order w __init__ i _init_order w fit, po ustawieniu
    self.trees i self.T."""

    ORDERS = ORDERS
    SUFFIXES: ClassVar[dict[str, Suffix]] = {
        "order": {"fixed": "", "shuffled": "_shuf", "random": "_rand"}}
    order: Order
    seed: int | None
    rng: np.random.Generator
    _rng_start: dict[str, Any]      # stan rng zaraz po fit() (reset_rng)
    trees: list[Any]
    T: int

    def _set_order(self, order: Order, seed: int | None) -> None:
        check_choice(type(self).__name__, "order", order, self.ORDERS)
        self.order, self.seed = order, seed

    def _init_order(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        if self.order == "shuffled":
            self.trees = [self.trees[j] for j in self.rng.permutation(self.T)]
        self._rng_start = self.rng.bit_generator.state      # stan po fit(), dla reset_rng

    def reset_rng(self) -> None:
        """Generator kolejności w stanie zaraz po fit() (także przy seed=None): następna
        predykcja losuje te same permutacje co pierwsza po fit(). Benchmark woła to przed
        każdym mierzonym wywołaniem (ForestMethods.run), więc wyniki order="random" nie
        zależą od n_repeats ani od kolejności scenariuszy. Bez tego kolejne wywołania
        losują nowe permutacje."""
        self.rng.bit_generator.state = self._rng_start

    def _trees_for_one(self) -> list[Any]:
        """Drzewa w kolejności, w jakiej pyta je jedna próbka w predict_one."""
        if self.order == "random":
            return [self.trees[j] for j in self.rng.permutation(self.T)]
        return self.trees

    def _random_orders(self, n: int) -> IntArray:
        """perm[i, k] = drzewo, które próbka i pyta w kroku k (order="random")."""
        perm = np.tile(np.arange(self.T, dtype=np.min_scalar_type(self.T)), (n, 1))
        return self.rng.permuted(perm, axis=1)

    def _ask_trees(self, X: Features, samples: IntArray, tree_ids: IntArray,
                   proba: bool = False) -> Iterator[tuple[IntArray, NDArray[Any]]]:
        """Próbka samples[i] pyta drzewo tree_ids[i]: (grupa próbek, predykcje jej drzewa)
        dla każdego drzewa z tree_ids. Próbki tego samego drzewa idą do niego jednym
        wywołaniem predict (proba=True: predict_proba, soft voting)."""
        idx = np.argsort(tree_ids, kind="stable")
        samples, tree_ids = samples[idx], tree_ids[idx]
        bounds = np.flatnonzero(np.diff(tree_ids)) + 1
        for group, j in zip(np.split(samples, bounds), tree_ids[np.r_[0, bounds]]):
            tree = self.trees[j]
            yield group, tree.predict_proba(X[group]) if proba else tree.predict(X[group])


class SequentialPruning(TreeOrder, ClassificationMethod):
    """Wczesny stop: drzewa głosują po kolei, aż reguła stopu podklasy uzna wynik za pewny."""

    def __init__(self, name: str | None = None, order: Order = "fixed",
                 seed: int | None = None) -> None:
        self._set_order(order, seed)
        super().__init__(name)

    def _fit(self, data: FitData) -> None:
        super()._fit(data)
        self._init_order()

    def _stop_batch(self, votes: IntArray) -> BoolArray:
        """Maska (n,) próbek, które mogą skończyć głosowanie; votes ma kształt (n, l)."""
        raise NotImplementedError

    def _stop_one(self, votes: IntArray) -> bool:
        """_stop_batch dla jednej próbki, votes ma kształt (l,). Podklasa może podać
        szybszą wersję skalarną."""
        return bool(self._stop_batch(votes[None, :])[0])

    def _votes_batch(self, X: Features) -> tuple[IntArray, IntArray]:
        """(głosy (n, l), liczba odpytanych drzew (n,)); suma głosów w wierszu = n_used."""
        if self.order == "random":
            return self._votes_batch_random(X)
        votes = np.zeros((len(X), self.l), dtype=int)
        n_used = np.full(len(X), self.T)
        active = np.arange(len(X))                  # próbki jeszcze niezdecydowane
        X_active = X                                # ich cechy, czyli X[active]
        for k, tree in enumerate(self.trees):
            votes[active, tree.predict(X_active)] += 1
            stop = self._stop_batch(votes[active])
            if stop.any():                          # cechy kopiujemy tylko, gdy ktoś odpadł
                n_used[active[stop]] = k + 1
                active = active[~stop]
                if len(active) == 0:
                    break
                X_active = X_active[~stop]
        return votes, n_used

    def _votes_batch_random(self, X: Features) -> tuple[IntArray, IntArray]:
        n = len(X)
        votes = np.zeros((n, self.l), dtype=int)
        n_used = np.full(n, self.T)
        perm = self._random_orders(n)
        active = np.arange(n)
        for k in range(self.T):
            for group, pred in self._ask_trees(X, active, perm[active, k]):
                votes[group, pred] += 1
            stop = self._stop_batch(votes[active])
            n_used[active[stop]] = k + 1
            active = active[~stop]
            if len(active) == 0:
                break
        return votes, n_used

    def _votes_one(self, x: Features) -> tuple[IntArray, int]:
        """(głosy (l,), liczba odpytanych drzew) dla jednej próbki."""
        votes = np.zeros(self.l, dtype=int)
        for k, tree in enumerate(self._trees_for_one()):
            votes[tree.predict(x)[0]] += 1
            if self._stop_one(votes):
                break
        return votes, k + 1
