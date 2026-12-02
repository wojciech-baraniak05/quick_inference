"""Wspólny interfejs metod inferencji dla lasu losowego (opis: docs/kod/methods/base.md)."""
import hashlib
import inspect
import json
from collections.abc import Callable, Hashable, Iterator
from pathlib import PurePath
from typing import Any, Literal, Self, get_args
from weakref import WeakKeyDictionary

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

Features = NDArray[np.float32]          # cechy w formacie drzew: float32, kształt (n, n_cech)
IntArray = NDArray[np.integer[Any]]     # głosy (n, l), indeksy klas, liczby drzew, progi
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Labels = NDArray[Any]                   # etykiety klas w typie rf.classes_
Prediction = tuple[Labels, IntArray]    # (y_pred, n_used) dla macierzy próbek
Order = Literal["fixed", "shuffled", "random"]
# tablica dla wszystkich klas | k najsilniejszych klas: lider i k - 1 rywali ("pair" = 2)
Multiclass = Literal["full", "pair"] | int
Calib = Literal["oob", "val"]           # dane kalibracji: uczące out-of-bag | zbiór walidacyjny
Task = Literal["classification", "regression"]
Forest = RandomForestClassifier | RandomForestRegressor

# przyrostki domyślnych nazw metod: parametr -> {wartość: przyrostek}; wartość domyślna nic
# nie dodaje. Kolejność przyrostków w nazwie wybiera metoda (InferenceMethod._suffix);
# multiclass ma dowolne k, więc przyrostek daje mu funkcja multiclass_suffix
NAME_SUFFIX: dict[str, dict[str, str]] = {
    "rivals": {"anonymous": "", "identified": "_id"},
    "smooth_mode": {"mean": "", "mass": "_mass"},
    "prior_balance": {"none": "", "balanced": "_bal"},
    "interval": {"wald": "", "exact": "_cp"},
    "voting": {"hard": "", "soft": "_soft"},
    "calib": {"oob": "", "val": "_val"},
    "ranking": {"mean_d_m": "", "accuracy": "_acc", "none": "_norank"},
    "rule": {"quantile": "", "normal": "_norm"},
    "order": {"fixed": "", "shuffled": "_shuf", "random": "_rand"},
    "calibrate": {"oob": "", "normal": "_ncal", "none": "_nocal"},
}
ORDERS: tuple[Order, ...] = get_args(Order)
CALIBS: tuple[Calib, ...] = get_args(Calib)


# --- walidacja parametrów konstruktorów; owner to nazwa klasy w komunikacie -----------------

def check_choice(owner: str, param: str, value: object, allowed: tuple[Any, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{owner}: {param} must be one of {allowed}, got {value!r}")


def check_pi(owner: str, pi: float, lower: float = 0.0, param: str = "pi") -> None:
    """Poziom ufności z przedziału (lower, 1]."""
    if not lower < pi <= 1:
        raise ValueError(f"{owner}: {param} must be in ({lower:g}, 1], got {pi}")


def check_at_least(owner: str, param: str, value: float, minimum: float) -> None:
    if value < minimum:
        raise ValueError(f"{owner}: {param} must be >= {minimum}, got {value}")


def check_multiclass(owner: str, value: object) -> None:
    """multiclass: "full", "pair" albo liczba klas k >= 2 (lider i k - 1 rywali)."""
    if value in ("full", "pair"):
        return
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 2:
        raise ValueError(f'{owner}: multiclass must be "full", "pair" or an integer k >= 2, '
                         f"got {value!r}")


def multiclass_k(multiclass: Multiclass) -> int | None:
    """k z ustawienia multiclass ("pair" = 2); None dla "full"."""
    if multiclass == "full":
        return None
    return 2 if multiclass == "pair" else int(multiclass)


def top_k(multiclass: Multiclass, l: int) -> int | None:
    """Liczba klas tablicy progów dla lasu o l klasach: None dla "full", inaczej min(k, l)."""
    k = multiclass_k(multiclass)
    return None if k is None else min(k, l)


def multiclass_suffix(multiclass: Multiclass) -> str:
    """Przyrostek nazwy: "full" nic, ustalone k (także "pair" = 2) -> _top{k}. Nie zależy od
    liczby klas zbioru, więc metoda ma tę samą nazwę na wszystkich zbiorach."""
    k = multiclass_k(multiclass)
    return "" if k is None else f"_top{k}"


def pi_tag(pi: float) -> str:
    """Poziom ufności w procentach do nazw plików i metod: 0.98 -> '98', 0.995 -> '99.5'."""
    return f"{round(pi * 100, 6):g}"


def to_float32(X: ArrayLike) -> Features:
    return np.ascontiguousarray(X, dtype=np.float32)


class FastTree:
    """Jedno drzewo lasu bez narzutu walidacji tree.predict."""

    __slots__ = ("apply", "leaf_class", "leaf_proba")
    apply: Callable[[Features], IntArray]       # próbki -> indeksy liści
    leaf_class: IntArray                        # indeks liścia -> indeks klasy
    leaf_proba: FloatArray                      # indeks liścia -> rozkład klas (n_węzłów, l)

    def __init__(self, estimator: DecisionTreeClassifier) -> None:
        tree = estimator.tree_
        if tree.value.shape[1] != 1:
            raise ValueError("FastTree supports only single-output trees (n_outputs=1)")
        self.apply = tree.apply
        value = tree.value[:, 0, :]
        self.leaf_class = value.argmax(axis=1)
        # jak DecisionTreeClassifier.predict_proba: wiersz liścia znormalizowany do sumy 1
        self.leaf_proba = np.ascontiguousarray(value / value.sum(axis=1, keepdims=True))

    def predict(self, X: Features) -> IntArray:
        return self.leaf_class[self.apply(X)]

    def predict_proba(self, X: Features) -> FloatArray:
        """Prawdopodobieństwa klas drzewa (soft voting), kształt (n, l)."""
        return self.leaf_proba[self.apply(X)]


class FastRegTree:
    """Jedno drzewo lasu regresyjnego: jak FastTree, ale liść daje wartość, a nie klasę."""

    __slots__ = ("apply", "leaf_value")
    apply: Callable[[Features], IntArray]       # próbki -> indeksy liści
    leaf_value: FloatArray                      # indeks liścia -> wyjście drzewa

    def __init__(self, estimator: DecisionTreeRegressor) -> None:
        tree = estimator.tree_
        if tree.value.shape[1] != 1:
            raise ValueError("FastRegTree supports only single-output trees (n_outputs=1)")
        self.apply = tree.apply
        self.leaf_value = np.ascontiguousarray(tree.value[:, 0, 0])

    def predict(self, X: Features) -> FloatArray:
        return self.leaf_value[self.apply(X)]


_FAST_TREES: WeakKeyDictionary[Forest, tuple[list[Any], list[Any]]] = WeakKeyDictionary()


def _fast_trees(rf: Forest, tree_cls: type[FastTree] | type[FastRegTree]) -> list[Any]:
    cached = _FAST_TREES.get(rf)
    if cached is None or cached[0] is not rf.estimators_:   # nowy las albo uczony ponownie
        cached = (rf.estimators_, [tree_cls(e) for e in rf.estimators_])
        _FAST_TREES[rf] = cached
    return cached[1]


def fast_trees(rf: RandomForestClassifier) -> list[FastTree]:
    """Lista FastTree w kolejności rf.estimators_, wspólna dla metod tego samego lasu."""
    return _fast_trees(rf, FastTree)


def fast_reg_trees(rf: RandomForestRegressor) -> list[FastRegTree]:
    """Lista FastRegTree w kolejności rf.estimators_, wspólna dla metod tego samego lasu."""
    return _fast_trees(rf, FastRegTree)


# --- wyniki pośrednie wspólne dla metod tego samego lasu (opis: docs/kod/methods/base.md) ----
# Kilka metod jednego lasu kalibruje się na tych samych danych: predykcje out-of-bag (HYPER,
# OWN, MARGIN*, metody regresyjne), predykcje na zbiorze walidacyjnym, ranking drzew MARGIN,
# tablice progów. forest_memo liczy każdą taką wielkość raz na las; wpis znika razem z lasem
# (albo po ponownym uczeniu, gdy zmienia się rf.estimators_). Klucz musi zawierać wszystko,
# od czego zależy wynik poza samym lasem (dane: array_key).

_FOREST_MEMO: WeakKeyDictionary[Forest, tuple[list[Any], dict[Hashable, Any]]] = \
    WeakKeyDictionary()


def readonly[V](value: V) -> V:
    """Tablice numpy w value (także w krotkach i listach) tylko do odczytu: wynik wspólny dla
    kilku metod nie może zostać zmieniony przez jedną z nich."""
    if isinstance(value, np.ndarray):
        value.flags.writeable = False
    elif isinstance(value, (tuple, list)):
        for v in value:
            readonly(v)
    return value


def array_key(*arrays: ArrayLike) -> tuple[Any, ...]:
    """Odcisk zawartości tablic do klucza forest_memo: kształt, typ i skrót bajtów."""
    key: list[Any] = []
    for a in arrays:
        a = np.ascontiguousarray(a)
        key += [a.shape, a.dtype.str, hashlib.blake2b(a.view(np.uint8).ravel(),
                                                       digest_size=16).hexdigest()]
    return tuple(key)


def forest_memo[V](rf: Forest, key: Hashable, compute: Callable[[], V]) -> V:
    """compute() raz na las i klucz; wynik (tylko do odczytu, readonly) jest wspólny dla
    wszystkich wywołań z tym samym lasem i kluczem."""
    entry = _FOREST_MEMO.get(rf)
    if entry is None or entry[0] is not rf.estimators_:     # nowy las albo uczony ponownie
        entry = (rf.estimators_, {})
        _FOREST_MEMO[rf] = entry
    memo = entry[1]
    if key not in memo:
        memo[key] = readonly(compute())
    return memo[key]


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


def stop_pair(votes: IntArray, threshold: IntArray) -> BoolArray:
    """Reguła dla pary lider - druga klasa: stop, gdy t_1 >= threshold[t_2] (stop_top, k = 2)."""
    return stop_top(votes, threshold, 2)


def stop_pair_one(votes: IntArray, threshold: IntArray) -> bool:
    """stop_pair dla jednej próbki, votes ma kształt (l,)."""
    return stop_top_one(votes, threshold, 2)


class InferenceMethod:
    """Bazowa klasa metod inferencji. Atrybuty bez wartości ustawia fit()."""

    name: str = "method"
    task: Task = "classification"
    pi: float | None = None     # poziom ufności; None dla metod, które go nie mają
    delta: float | None = None  # tolerancja w regresji; None dla metod, które jej nie mają
    rf: Any                     # RandomForestClassifier (w regresji RandomForestRegressor)
    trees: list[Any]            # FastTree (w regresji FastRegTree)
    classes: Labels
    T: int                      # liczba drzew
    l: int                      # liczba klas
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
        """Przyrostki nazwy dla podanych parametrów, w tej kolejności (NAME_SUFFIX)."""
        return "".join(multiclass_suffix(getattr(self, p)) if p == "multiclass"
                       else NAME_SUFFIX[p][getattr(self, p)] for p in params)

    def fit(self, rf: RandomForestClassifier, X_train: ArrayLike | None = None,
            y_train: ArrayLike | None = None, X_val: ArrayLike | None = None,
            y_val: ArrayLike | None = None) -> Self:
        """X_train, y_train: dane, na których uczono las; X_val, y_val: zbiór walidacyjny,
        którego las nie widział (dla metod z calib="val"). Metoda bierze z nich to, czego
        potrzebuje, reszta jest ignorowana."""
        if not hasattr(rf, "classes_"):
            raise ValueError(f"{self.name}: classification method, "
                             f"but the forest is {type(rf).__name__}")
        self.rf = rf
        self.trees = fast_trees(rf)
        self.classes = rf.classes_
        self.T = len(self.trees)
        self.l = len(self.classes)
        self.n_features = rf.n_features_in_
        return self

    def _X32(self, X: ArrayLike) -> Features:
        """Cechy w formacie dla self.trees. FastTree nie waliduje wejścia, więc kształt
        jest sprawdzany tutaj, raz na wywołanie predykcji."""
        X = to_float32(X)
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"{self.name}: X has shape {X.shape}, "
                             f"expected (n, {self.n_features})")
        return X

    def predict_batch(self, X: ArrayLike) -> Prediction:
        raise NotImplementedError

    def predict_one(self, x: ArrayLike) -> tuple[Any, int]:
        """Predykcja jednej próbki o kształcie (1, n_cech): (etykieta, liczba odpytanych drzew)."""
        raise NotImplementedError

    def predict_votes_batch(self, X: ArrayLike) -> tuple[Labels, IntArray, NDArray[Any]]:
        """Klasyfikacja: (y_pred, n_used, votes) - predict_batch razem z głosami odpytanych
        drzew (n, l), z których metoda wzięła predykcję (soft voting: sumy albo średnie
        prawdopodobieństw). Ten sam przebieg co predict_batch, więc benchmark mierzy czas tego
        wywołania, a rozkład (proba_from_votes) liczy poza pomiarem, bez drugiego przebiegu."""
        raise NotImplementedError

    def predict_votes_one(self, x: ArrayLike) -> tuple[Any, int, NDArray[Any]]:
        """predict_votes_batch dla jednej próbki (1, n_cech): (etykieta, n_used, votes (l,))."""
        raise NotImplementedError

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

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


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


class FixedVoting(InferenceMethod):
    """Hard voting stałej listy drzew self.voters, tej samej dla każdej próbki."""

    voters: list[FastTree]

    def fit(self, rf: RandomForestClassifier, X_train: ArrayLike | None = None,
            y_train: ArrayLike | None = None, X_val: ArrayLike | None = None,
            y_val: ArrayLike | None = None) -> Self:
        super().fit(rf)
        self.voters = self.trees
        return self

    def _votes_batch(self, X: Features) -> IntArray:
        votes = np.zeros((len(X), self.l), dtype=int)
        rows = np.arange(len(X))
        for tree in self.voters:
            votes[rows, tree.predict(X)] += 1
        return votes

    def predict_votes_batch(self, X: ArrayLike) -> tuple[Labels, IntArray, IntArray]:
        votes = self._votes_batch(self._X32(X))
        return (self.classes[votes.argmax(axis=1)], np.full(len(votes), len(self.voters)),
                votes)

    def predict_batch(self, X: ArrayLike) -> Prediction:
        y, n_used, _ = self.predict_votes_batch(X)
        return y, n_used

    def _votes_one(self, x: Features) -> IntArray:
        votes = np.zeros(self.l, dtype=int)
        for tree in self.voters:
            votes[tree.predict(x)[0]] += 1
        return votes

    def predict_votes_one(self, x: ArrayLike) -> tuple[Any, int, IntArray]:
        votes = self._votes_one(self._X32(x))
        return self.classes[votes.argmax()], len(self.voters), votes

    def predict_one(self, x: ArrayLike) -> tuple[Any, int]:
        y, n_used, _ = self.predict_votes_one(x)
        return y, n_used


class TreeOrder:
    """Kolejność odpytywania drzew przy wczesnym stopie (klasyfikacja i regresja):
    "fixed" - kolejność lasu, "shuffled" - jedna losowa permutacja lasu dla wszystkich
    próbek, ustalana w fit, "random" - osobna losowa kolejność dla każdej próbki.

    Klasa używająca: woła _set_order w __init__ i _init_order w fit, po ustawieniu
    self.trees i self.T."""

    ORDERS = ORDERS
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


class SequentialPruning(TreeOrder, InferenceMethod):
    """Wczesny stop: drzewa głosują po kolei, aż reguła stopu podklasy uzna wynik za pewny."""

    def __init__(self, name: str | None = None, order: Order = "fixed",
                 seed: int | None = None) -> None:
        self._set_order(order, seed)
        super().__init__(name)

    def fit(self, rf: RandomForestClassifier, X_train: ArrayLike | None = None,
            y_train: ArrayLike | None = None, X_val: ArrayLike | None = None,
            y_val: ArrayLike | None = None) -> Self:
        super().fit(rf)
        self._init_order()
        return self

    def _stop_batch(self, votes: IntArray) -> BoolArray:
        """Maska (n,) próbek, które mogą skończyć głosowanie; votes ma kształt (n, l)."""
        raise NotImplementedError

    def _stop_one(self, votes: IntArray) -> bool:
        """_stop_batch dla jednej próbki, votes ma kształt (l,). Podklasa może podać
        szybszą wersję skalarną."""
        return bool(self._stop_batch(votes[None, :])[0])

    def predict_votes_batch(self, X: ArrayLike) -> tuple[Labels, IntArray, NDArray[Any]]:
        votes, n_used = self._votes_batch(self._X32(X))
        return self.classes[votes.argmax(axis=1)], n_used, votes

    def predict_batch(self, X: ArrayLike) -> Prediction:
        y, n_used, _ = self.predict_votes_batch(X)
        return y, n_used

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

    def predict_votes_one(self, x: ArrayLike) -> tuple[Any, int, NDArray[Any]]:
        votes, n_used = self._votes_one(self._X32(x))
        return self.classes[votes.argmax()], n_used, votes

    def predict_one(self, x: ArrayLike) -> tuple[Any, int]:
        y, n_used, _ = self.predict_votes_one(x)
        return y, n_used
