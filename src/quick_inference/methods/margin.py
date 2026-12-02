"""Wczesny stop oparty na marginesie lasu: Barbareschi, Emmanuele, "A Margin Based
Early-Stopping Approach for Random Forest Classifiers" (DSN-W 2025), oraz warianty własne:
MarginPi (N* dobierane pod poziom zgodności pi zamiast wzoru z marginesu) i MarginWorstCase
(N* z pesymistycznego marginesu: tyle drzew, żeby decyzja przetrwała dowolny podzbiór).
Opis: docs/metody/Metoda MARGIN.md, kod: docs/kod/methods/margin.md."""
from typing import Literal, Self, get_args

import numpy as np
from numpy.typing import ArrayLike
from sklearn.ensemble import RandomForestClassifier

from .base import (CALIBS, Calib, FixedVoting, FloatArray, IntArray, array_key, check_choice,
                   check_pi, forest_memo, pi_tag)
from .oob import oob_predictions, sample_rows
from .validation import val_predictions

Ranking = Literal["mean_d_m", "accuracy", "none"]
# reguła N* w MarginWorstCase: kwantyl potrzebnych liczb drzew | wzór T(1 - mu + k sigma)
Rule = Literal["quantile", "normal"]
RULES: tuple[Rule, ...] = get_args(Rule)
WC_DEFAULT_PI = 0.98
WC_DEFAULT_K = 2.0              # ok. 97,7% próbek przy normalnym rozkładzie marginesu
RANKINGS: tuple[Ranking, ...] = get_args(Ranking)


def calibration_predictions(rf: RandomForestClassifier, X_train: ArrayLike, y_train: ArrayLike,
                           n_calib: int | None = None, seed: int = 0) -> tuple[IntArray, IntArray]:
    """Zbiór kalibracyjny z predykcji out-of-bag: (pred, y), gdzie pred[i, n] to indeks
    klasy drzewa i dla próbki n (-1: drzewo widziało próbkę), a y[n] to klasa prawdziwa."""
    X_train, y_train = np.asarray(X_train), np.asarray(y_train)
    if len(y_train) != len(X_train):
        raise ValueError(f"X_train has {len(X_train)} rows, y_train {len(y_train)}")
    rows = sample_rows(rf, X_train, n_calib, seed)
    y = np.searchsorted(rf.classes_, y_train[rows])
    pred = np.full((len(rf.estimators_), len(rows)), -1, dtype=np.int16)
    for i, (oob, p) in enumerate(oob_predictions(rf, X_train, rows)):
        pred[i, oob] = p
    ok = (pred >= 0).sum(axis=0) >= 2       # margines bez jednego drzewa musi być określony
    return pred[:, ok], y[ok]


def votes_from_predictions(pred: IntArray, l: int) -> IntArray:
    """votes[n, c] = ile drzew głosuje na klasę c dla próbki n (-1 w pred pomijane)."""
    return np.stack([(pred == c).sum(axis=0) for c in range(l)], axis=1)


def vote_margin(votes: IntArray, y: IntArray) -> FloatArray:
    """(głosy klasy prawdziwej - głosy najlepszej innej klasy) / liczba głosów."""
    rows = np.arange(len(votes))
    others = votes.copy()
    others[rows, y] = -1                            # klasa prawdziwa poza konkursem
    return (votes[rows, y] - others.max(axis=1)) / votes.sum(axis=1)


def margin_stats(votes: IntArray, y: IntArray) -> tuple[float, float]:
    """(mu, sigma) marginesu próbek poprawnie sklasyfikowanych przez głosowanie."""
    correct = votes.argmax(axis=1) == y
    if not correct.any():
        raise ValueError("no calibration sample is classified correctly")
    mg = vote_margin(votes[correct], y[correct])
    return float(mg.mean()), float(mg.std())


def n_trees_from_margin(T: int, mu: float, sigma: float, k: float) -> int:
    """N* = T * (mu + k * sigma), zaokrąglone w górę i ograniczone do [1, T]. Artykuł nie
    podaje zaokrąglenia; sufit jest zachowawczy (w razie wątpliwości jedno drzewo więcej)."""
    return int(np.clip(np.ceil(T * (mu + k * sigma)), 1, T))


def margin_drop(pred: IntArray, y: IntArray, l: int) -> FloatArray:
    """Kryterium MeanD-M: średni spadek marginesu po usunięciu drzewa (-inf: brak głosów)."""
    votes = votes_from_predictions(pred, l)
    mg = vote_margin(votes, y)
    # skutek usunięcia drzewa zależy tylko od klasy, na którą głosowało,
    # więc spadek liczymy raz dla pary (próbka, klasa), a nie dla każdego drzewa
    drops = np.empty((len(y), l))
    for c in range(l):
        without = votes.copy()
        without[:, c] -= 1      # tam, gdzie nikt nie głosował na c, wynik nie jest czytany
        drops[:, c] = mg - vote_margin(without, y)
    result = np.full(len(pred), -np.inf)
    for i, p in enumerate(pred):
        voting = np.flatnonzero(p >= 0)
        if len(voting):
            result[i] = drops[voting, p[voting]].mean()
    return result


def tree_accuracy(pred: IntArray, y: IntArray) -> FloatArray:
    """Trafność każdego drzewa na próbkach, na które głosuje (-inf, gdy na żadną)."""
    voting = pred >= 0
    count = voting.sum(axis=1)
    hits = ((pred == y) & voting).sum(axis=1)
    return np.where(count > 0, hits / np.maximum(count, 1), -np.inf)


def rank_trees(pred: IntArray, y: IntArray, l: int, ranking: Ranking = "mean_d_m") -> IntArray:
    """Indeksy drzew od najważniejszego; remisy rozstrzyga kolejność lasu."""
    if ranking == "none":
        return np.arange(len(pred))
    if ranking == "mean_d_m":
        score = margin_drop(pred, y, l)
    elif ranking == "accuracy":
        score = tree_accuracy(pred, y)
    else:
        raise ValueError(f"unknown ranking {ranking!r}, expected one of {RANKINGS}")
    return np.argsort(-score, kind="stable")


def agreement_curve(pred: IntArray, order: IntArray, l: int) -> FloatArray:
    """agree[n-1] dla n = 1..T: odsetek próbek, dla których głosowanie n pierwszych drzew
    order daje tę samą klasę co głosowanie wszystkich drzew (remis -> niższy indeks klasy,
    jak w FixedVoting). Głosy -1 w pred (drzewo widziało próbkę) są pomijane; próbka, na
    którą nie głosowało jeszcze żadne z n drzew, liczy się jako niezgodna."""
    rows = np.arange(pred.shape[1])
    full = votes_from_predictions(pred, l).argmax(axis=1)
    votes = np.zeros((len(rows), l), dtype=np.int32)
    agree = np.empty(len(order))
    for n, i in enumerate(order):
        voting = pred[i] >= 0
        votes[rows[voting], pred[i, voting]] += 1
        agree[n] = ((votes.argmax(axis=1) == full) & (votes.max(axis=1) > 0)).mean()
    return agree


def n_trees_for_agreement(agree: FloatArray, pi: float) -> int:
    """Najmniejsze n, od którego zgodność agree jest >= pi dla każdej liczby drzew n..T.
    Krzywa nie musi być monotoniczna; warunek "od n do końca" nie pozwala trafić na
    przypadkowy szczyt przed spadkiem poniżej pi. Po wszystkich drzewach zgodność to 1."""
    bad = np.flatnonzero(agree < pi)
    return int(bad[-1]) + 2 if len(bad) else 1


def trees_needed(votes: IntArray, T: int) -> IntArray:
    """n_x = ceil(T * (m - L + 1) / m) w [1, T] dla każdej próbki, gdzie m to liczba głosów,
    a L przewaga lidera nad drugą klasą. Przy m = T (zbiór walidacyjny) n_x = T - L + 1:
    usunięcie T - n_x = L - 1 drzew zostawia liderowi ścisłą przewagę nawet wtedy, gdy
    wszystkie usunięte głosowały na niego, więc decyzja przetrwa dowolny podzbiór n_x drzew.
    Przy OOB (m ok. 0,37 T) ułamek (m - L + 1) / m jest przeskalowany na T (przybliżenie).
    Remis (L = 0) -> T."""
    votes = np.asarray(votes)
    top = np.sort(votes, axis=1)
    lead = (top[:, -1] - top[:, -2]).astype(np.int64)
    m = votes.sum(axis=1).astype(np.int64)
    need = np.where(m > 0, -(-T * (m - lead + 1) // np.maximum(m, 1)), T)   # sufit, int
    return np.clip(need, 1, T)


def n_trees_for_quantile(need: IntArray, pi: float) -> int:
    """Najmniejsze n, przy którym n_x <= n dla co najmniej części pi próbek (kwantyl
    "w górę" rzędu pi potrzebnych liczb drzew)."""
    need = np.sort(np.asarray(need))
    count = int(np.ceil(pi * len(need) - 1e-9))     # 0.98 * 100 = 98.000...01 -> 98
    return int(need[max(count, 1) - 1])


class RankedVoting(FixedVoting):
    """Wspólna część MARGIN i MarginPi: zbiór kalibracyjny (out-of-bag albo walidacyjny)
    i ranking drzew; głosuje N* pierwszych drzew rankingu, tyle samo dla każdej próbki.
    Podklasa w fit woła _calibrate, ustawia self.n_star i woła _set_voters."""

    ranking_order: IntArray     # indeksy drzew od najważniejszego (rank_trees)
    n_star: int

    def __init__(self, ranking: Ranking = "mean_d_m", n_calib: int | None = 20000,
                 name: str | None = None, calib: Calib = "oob") -> None:
        check_choice(type(self).__name__, "ranking", ranking, RANKINGS)
        check_choice(type(self).__name__, "calib", calib, CALIBS)
        self.ranking, self.n_calib, self.calib = ranking, n_calib, calib
        super().__init__(name)

    def _calibrate(self, X_train: ArrayLike | None, y_train: ArrayLike | None,
                   X_val: ArrayLike | None, y_val: ArrayLike | None) -> tuple[IntArray, IntArray]:
        """(pred, y) zbioru kalibracyjnego; ustawia ranking_order. Po super().fit(rf)."""
        if self.calib == "val":
            if X_val is None or y_val is None:
                raise ValueError(f"{self.name}: calib='val' needs a labelled validation set in "
                                 f"fit(rf, X_train, y_train, X_val, y_val) "
                                 f"(benchmark.val_size > 0)")
            pred, y = val_predictions(self.rf, X_val, y_val, self.n_calib)
        else:
            if X_train is None or y_train is None:
                raise ValueError(f"{self.name}: fit(rf, X_train, y_train) needs the forest's "
                                 f"labelled training data (margin calibration)")
            pred, y = calibration_predictions(self.rf, X_train, y_train, self.n_calib)
        # ranking zależy tylko od zbioru kalibracyjnego: wspólny dla metod MARGIN* tego lasu
        self.ranking_order = forest_memo(
            self.rf, ("rank_trees", self.ranking, self.l, *array_key(pred, y)),
            lambda: rank_trees(pred, y, self.l, self.ranking))
        return pred, y

    def _set_voters(self) -> None:
        self.voters = [self.trees[i] for i in self.ranking_order[:self.n_star]]


class MarginEarlyStop(RankedVoting):
    """Głosuje N* = T * (mu + k * sigma) pierwszych drzew rankingu, tyle samo dla każdej próbki.
    mu, sigma i ranking z predykcji out-of-bag albo (calib="val") na zbiorze walidacyjnym."""

    mu: float
    sigma: float

    def __init__(self, k: float = 0.0, ranking: Ranking = "mean_d_m",
                 n_calib: int | None = 20000, name: str | None = None,
                 calib: Calib = "oob") -> None:
        self.k = k
        super().__init__(ranking, n_calib, name, calib)

    def _default_name(self) -> str:
        return f"MARGIN_k{self.k:g}{self._suffix('ranking', 'calib')}"

    def fit(self, rf: RandomForestClassifier, X_train: ArrayLike | None = None,
            y_train: ArrayLike | None = None, X_val: ArrayLike | None = None,
            y_val: ArrayLike | None = None) -> Self:
        super().fit(rf)
        pred, y = self._calibrate(X_train, y_train, X_val, y_val)
        self.mu, self.sigma = margin_stats(votes_from_predictions(pred, self.l), y)
        return self.set_k(self.k)

    def set_k(self, k: float) -> Self:
        """Zmienia k i liczbę głosujących drzew bez ponownej kalibracji (nazwa zostaje)."""
        self.k = k
        self.n_star = n_trees_from_margin(self.T, self.mu, self.sigma, k)
        self._set_voters()
        return self


class MarginPi(RankedVoting):
    """Wariant własny MARGIN: ten sam ranking, ale N* to najmniejsza liczba drzew, od której
    głosowanie pierwszych drzew rankingu zgadza się z pełnym lasem na co najmniej części pi
    zbioru kalibracyjnego (agreement_curve, n_trees_for_agreement), zamiast wzoru
    T * (mu + k * sigma), który nie jest związany z żadnym poziomem zgodności."""

    agreement: FloatArray       # agreement[n-1]: zgodność n pierwszych drzew na kalibracji

    def __init__(self, pi: float = 0.98, ranking: Ranking = "mean_d_m",
                 n_calib: int | None = 20000, name: str | None = None,
                 calib: Calib = "oob") -> None:
        check_pi(type(self).__name__, pi)
        self.pi = pi
        super().__init__(ranking, n_calib, name, calib)

    def _default_name(self) -> str:
        return f"MARGINPI_pi{pi_tag(self.pi)}{self._suffix('ranking', 'calib')}"

    def fit(self, rf: RandomForestClassifier, X_train: ArrayLike | None = None,
            y_train: ArrayLike | None = None, X_val: ArrayLike | None = None,
            y_val: ArrayLike | None = None) -> Self:
        super().fit(rf)
        pred, _ = self._calibrate(X_train, y_train, X_val, y_val)
        self.agreement = agreement_curve(pred, self.ranking_order, self.l)
        return self.set_pi(self.pi)

    def set_pi(self, pi: float) -> Self:
        """Zmienia pi i liczbę głosujących drzew bez ponownej kalibracji (nazwa zostaje)."""
        check_pi(type(self).__name__, pi)
        self.pi = pi
        self.n_star = n_trees_for_agreement(self.agreement, pi)
        self._set_voters()
        return self


class MarginWorstCase(RankedVoting):
    """Wariant własny MARGIN: ten sam ranking, N* z pesymistycznego marginesu. Próbka
    o przewadze L z m głosów zachowuje decyzję dla dowolnego podzbioru n > m (1 - M) drzew
    (trees_needed), więc stałe N* wyznaczają próbki o małym marginesie:
    rule="quantile" - N* = kwantyl rzędu pi potrzebnych liczb drzew (margines lider - druga
        klasa, wszystkie próbki kalibracyjne; ma pi, n_trees_for_quantile),
    rule="normal"   - N* = T (1 - mu + k sigma), mu i sigma jak w MARGIN (margin_stats;
        bez pi)."""

    need: IntArray              # quantile: posortowane potrzebne liczby drzew próbek
    mu: float                   # normal
    sigma: float

    def __init__(self, rule: Rule = "quantile", pi: float | None = None,
                 k: float | None = None, ranking: Ranking = "mean_d_m",
                 n_calib: int | None = 20000, name: str | None = None,
                 calib: Calib = "oob") -> None:
        owner = type(self).__name__
        check_choice(owner, "rule", rule, RULES)
        if rule == "quantile":
            if k is not None:
                raise ValueError(f"{owner}: k is used only with rule='normal' (got k={k})")
            pi = WC_DEFAULT_PI if pi is None else pi
            check_pi(owner, pi)
        else:
            if pi is not None:
                raise ValueError(f"{owner}: pi is used only with rule='quantile' (got pi={pi})")
            k = WC_DEFAULT_K if k is None else k
        self.rule, self.pi, self.k = rule, pi, k
        super().__init__(ranking, n_calib, name, calib)

    def _default_name(self) -> str:
        level = f"pi{pi_tag(self.pi)}" if self.rule == "quantile" else f"k{self.k:g}"
        return f"MARGINWC_{level}{self._suffix('rule', 'ranking', 'calib')}"

    def fit(self, rf: RandomForestClassifier, X_train: ArrayLike | None = None,
            y_train: ArrayLike | None = None, X_val: ArrayLike | None = None,
            y_val: ArrayLike | None = None) -> Self:
        super().fit(rf)
        pred, y = self._calibrate(X_train, y_train, X_val, y_val)
        votes = votes_from_predictions(pred, self.l)
        if self.rule == "quantile":
            self.need = np.sort(trees_needed(votes, self.T))
            return self.set_pi(self.pi)
        self.mu, self.sigma = margin_stats(votes, y)
        return self.set_k(self.k)

    def _check_rule(self, rule: Rule, method: str) -> None:
        if self.rule != rule:
            raise ValueError(f"{self.name}: {method} needs rule={rule!r}, got {self.rule!r}")

    def set_pi(self, pi: float) -> Self:
        """rule="quantile": zmienia pi i N* bez ponownej kalibracji (nazwa zostaje)."""
        self._check_rule("quantile", "set_pi")
        check_pi(type(self).__name__, pi)
        self.pi = pi
        self.n_star = n_trees_for_quantile(self.need, pi)
        self._set_voters()
        return self

    def set_k(self, k: float) -> Self:
        """rule="normal": zmienia k i N* bez ponownej kalibracji (nazwa zostaje)."""
        self._check_rule("normal", "set_k")
        self.k = k
        # T (1 - mu + k sigma) = T ((1 - mu) + k sigma): ten sam sufit i obcięcie co w MARGIN
        self.n_star = n_trees_from_margin(self.T, 1 - self.mu, self.sigma, k)
        self._set_voters()
        return self
