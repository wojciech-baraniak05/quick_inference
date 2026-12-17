"""Wczesny stop z regułą softmax na głosach (metoda własna): stop, gdy softmax(beta * głosy)
daje liderowi prawdopodobieństwo >= pi. Dla dwóch klas to stały próg przewagi głosów, jak
"score margin" (Daghero i in., VLSI-SoC 2021) albo granica SPRT (porównanie w Schwing i in.,
CVPR 2011). beta (odwrotność temperatury) jest podana wprost albo kalibrowana: największa
beta, przy której zgodność z pełnym lasem na zbiorze kalibracyjnym (out-of-bag albo
walidacyjnym) jest >= pi dla niej i każdej mniejszej. voting="soft": ta sama reguła na
sumach prawdopodobieństw klas z liści drzew, kalibrowana pod soft voting całego lasu.
Opis: docs/metody/Metoda SOFTMAX.md, kod: docs/kod/methods/softmax.md."""
import math
from typing import Any, ClassVar, Literal, get_args

import numpy as np
from numpy.typing import NDArray
from scipy.stats import beta as beta_dist

from .base import ActiveSet, FitData, SequentialPruning, top_votes
from .calib_data import (calibration_leaf_ids, calibration_votes, nonempty_votes,
                         val_predictions, votes_from_predictions, VAL_PURPOSE)
from .glee import VOTINGS, Voting
from .hyper import urn_composition
from .memo import array_key, forest_memo
from .params import check_choice, check_pi, pi_tag
from .types import (CALIB_SUFFIX, CALIBS, BoolArray, Calib, Features, FloatArray, IntArray,
                    Order, Suffix)

# warunek zgodności przy kalibracji: odsetek punktowy | górna granica Cloppera-Pearsona
Bound = Literal["point", "cp"]
BOUNDS: tuple[Bound, ...] = get_args(Bound)
CP_LEVEL = 0.95                 # jednostronny poziom granicy Cloppera-Pearsona (bound="cp")
CALIB_SEED = 0                  # losowanie trajektorii kalibracyjnych (urna, order="random")
NEWTON_STEPS = 60
NEWTON_TOL = 1e-12              # dokładność min_beta w skali log
EDGE_SLACK = 1e-9               # calibrate_beta: względna odległość wyniku od progu


def top_gaps(votes: IntArray) -> IntArray:
    """(n, l - 1): przewaga lidera nad kolejnymi klasami, rosnąco (kolumna 0: drugi)."""
    top = top_votes(votes, votes.shape[1])
    return top[:, :1] - top[:, 1:]


def min_beta(gaps: IntArray, pi: float) -> FloatArray:
    """(n,): najmniejsza beta, przy której softmax lidera osiąga pi, czyli pierwiastek
    sum_j exp(-beta d_j) = (1 - pi) / pi dla przewag d_j z top_gaps; inf przy remisie
    lidera. Dwie klasy: logit(pi) / d. Więcej klas: metoda Newtona na logarytmie sumy,
    log sum_j exp(-beta d_j) = -beta d_0 + log(1 + sum_{j>0} exp(-beta (d_j - d_0))) (funkcja
    wypukła i malejąca), od dolnej granicy, przy której sam drugi daje (1 - pi) / pi, więc
    kroki zbliżają się do pierwiastka z lewej strony, nie przeskakując go. Każdy wiersz
    kończy, gdy sam osiągnie NEWTON_TOL, więc ten sam stan daje zawsze ten sam wynik."""
    log_eps = math.log((1 - pi) / pi)
    out = np.full(len(gaps), np.inf)
    ok = gaps[:, 0] > 0
    d0 = gaps[ok, 0].astype(float)
    rest = gaps[ok, 1:] - gaps[ok, :1]                  # >= 0: przewagi ponad najbliższą
    b = -log_eps / d0
    todo = np.arange(len(b) if rest.shape[1] else 0)    # dwie klasy: b to już pierwiastek
    for _ in range(NEWTON_STEPS):
        r, bt = rest[todo], b[todo]
        e = np.exp(-bt[:, None] * r)
        s = 1 + e.sum(axis=1)
        h = np.log(s) - bt * d0[todo] - log_eps         # >= 0 na lewo od pierwiastka
        live = h > NEWTON_TOL
        todo, r, e, s, h = todo[live], r[live], e[live], s[live], h[live]
        if len(todo) == 0:
            break
        b[todo] += h / (d0[todo] + (e * r).sum(axis=1) / s)    # h / (-h'(b))
    out[ok] = b
    return out


def urn_trajectories(votes: IntArray, T: int, rng: np.random.Generator) -> IntArray:
    """(T, n): trajektoria głosów każdej próbki z głosami votes[n] (choć jeden głos) jako
    losowanie bez zwracania z urny T kul o składzie przeskalowanym do T (urn_composition, jak
    a priori HYPER). Pozwala kalibrować na out-of-bag (ok. 37% lasu na próbkę) tak, jakby
    głosował cały las."""
    n, l = votes.shape
    balls = np.repeat(np.tile(np.arange(l, dtype=np.int16), n), urn_composition(votes, T).ravel())
    return rng.permuted(balls.reshape(n, T), axis=1).T


def urn_leaf_trajectories(ids: IntArray, T: int, rng: np.random.Generator) -> IntArray:
    """(T, n'): urny dla soft votingu. ids[i, n] to liść (wiersz tabeli rozkładów klas)
    drzewa i dla próbki n, -1: drzewo widziało próbkę. Urna próbki z m drzewami out-of-bag
    ma każde z nich floor(T / m) albo ceil(T / m) razy: metoda największych reszt przy
    równych wagach (jak urn_composition), więc nadwyżki dostają losowe drzewa. Trajektoria
    to urna w losowej kolejności. Próbki bez drzew out-of-bag odpadają (n' kolumn)."""
    ids = ids[:, (ids >= 0).any(axis=0)]
    m = (ids >= 0).sum(axis=0)
    shuffled = rng.permuted(ids, axis=0)
    # liście out-of-bag na początek kolumny, w losowej kolejności; slot k urny to liść k mod m
    front = np.take_along_axis(shuffled, np.argsort(shuffled < 0, axis=0, kind="stable"),
                               axis=0)
    urn = np.take_along_axis(front, np.arange(T)[:, None] % m, axis=0)
    return rng.permuted(urn, axis=0)


def urn_scale(ids: IntArray, T: int) -> FloatArray:
    """(n',): poprawka rozrzutu urn z urn_leaf_trajectories (te same kolumny), sqrt(m (T - 1)
    / ((m - 1) T)) dla m drzew out-of-bag próbki; m = 1: 1 (rozrzutu nie da się ocenić).
    Urna ma tylko m różnych wektorów, więc wariancja jej populacji (dzielnik m) jest
    w oczekiwaniu (m - 1) / m wariancji drzew, a wariancja populacji T drzew lasu - (T - 1) / T.
    Bez poprawki krok urny jest za mało losowy i beta wychodzi za duża (kalibracja
    optymistyczna); change_points z scale mnoży odchylenia od średniej urny przez ten czynnik."""
    m = (ids >= 0).sum(axis=0)
    m = m[m > 0].astype(float)
    return np.sqrt(np.where(m > 1, m * (T - 1) / (np.maximum(m - 1, 1) * T), 1.0))


def change_points(ordered: IntArray, l: int, pi: float, table: FloatArray | None = None,
                  scale: FloatArray | None = None) -> tuple[FloatArray, IntArray, float]:
    """Krzywa kalibracji: ordered[k, n] to głos k-tego odpytanego drzewa dla próbki n (-1:
    brak głosu). Przy table (soft voting) ordered[k, n] to wiersz table (R, l): rozkład klas
    liścia drzewa, który dodaje się do głosów zamiast jedynki. scale (n,), tylko z table
    (urn_scale): wkład drzewa próbki to średnia + scale (wektor - średnia), gdzie średnia
    to średni wkład wszystkich drzew jej trajektorii. Stan po k głosach to więc
    scale S_k + k (1 - scale) średnia, a pełne głosowanie się nie zmienia.
    Zwraca (values, disagree, top):
    rosnące progi beta, przy których zmienia się liczba próbek niezgodnych z głosowaniem
    wszystkich swoich drzew (remis -> niższy indeks), tę liczbę od progu values[j] do
    następnego (poniżej values[0]: 0) i największą beta, przy której któraś próbka w ogóle
    zaczyna stopować (-inf: żadna, np. same remisy).

    Próbka stopuje przy danej beta w pierwszym stanie z min_beta <= beta, więc liczą się
    tylko rekordy, czyli stany, w których bieżące minimum min_beta spada (kolejne rekordy
    mają coraz mniejsze progi). Gdy beta rośnie i mija rekord k, próbka stopuje w nim zamiast
    w rekordzie k + 1 (albo na końcu, ze zgodnością): liczba niezgodnych zmienia się
    o zgodna[k + 1] - zgodna[k]. Ta zmiana jest znana, gdy przychodzi rekord k + 1, więc
    pętla trzyma tylko ostatni rekord każdej próbki i zapisuje niezerowe zmiany. Próbka bez
    stopu na zbiorze kalibracyjnym liczy się jako zgodna."""
    n_samples = ordered.shape[1]
    if scale is not None and table is None:
        raise ValueError("change_points: scale needs table (soft voting)")
    if table is None:
        full = votes_from_predictions(ordered, l).argmax(axis=1)    # remis -> niższy indeks
        votes = np.zeros((n_samples, l), dtype=np.int64)
    else:
        # sumy w tej samej kolejności co w pętli niżej i w predykcji: te same liczby, bitowo
        total = np.zeros((n_samples, l))
        for row in ordered:
            voted = row >= 0
            total[voted] += table[row[voted]]
        full = total.argmax(axis=1)
        votes = np.zeros((n_samples, l))
        if scale is not None:
            mean = total / np.maximum((ordered >= 0).sum(axis=0), 1)[:, None]
            asked = np.zeros(n_samples)             # liczba głosów każdej próbki do tej pory
    best = np.full(n_samples, np.inf)               # próg ostatniego rekordu próbki
    agree = np.ones(n_samples, dtype=np.int64)      # zgodność w nim (bez rekordu: koniec, 1)
    cols = np.arange(n_samples)
    events: list[tuple[FloatArray, IntArray]] = []
    top = -np.inf

    def emit(n: IntArray, after: IntArray) -> None:
        change = after - agree[n]
        nz = change != 0
        events.append((best[n[nz]], change[nz]))

    for row in ordered:
        voted = row >= 0
        n = cols[voted]
        if table is None:
            votes[n, row[voted]] += 1
        else:
            votes[n] += table[row[voted]]
        state = votes[n]
        if scale is not None:
            asked[n] += 1
            c = scale[n, None]
            state = c * state + (asked[n, None] * (1 - c)) * mean[n]
        b = min_beta(top_gaps(state), pi)
        new = b < best[n]
        if new.any():
            n, b, state = n[new], b[new], state[new]
            top = max(top, float(b.max()))
            now = (state.argmax(axis=1) == full[n]).astype(np.int64)
            had = np.isfinite(best[n])
            emit(n[had], now[had])
            best[n], agree[n] = b, now
    emit(cols[np.isfinite(best)], np.ones(n_samples, dtype=np.int64)[np.isfinite(best)])
    b = np.concatenate([e[0] for e in events])
    change = np.concatenate([e[1] for e in events])
    order = np.argsort(b, kind="stable")
    b, total = b[order], np.cumsum(change[order])
    values = np.unique(b)
    last = np.searchsorted(b, values, side="right") - 1          # ostatnie zdarzenie progu
    return values, total[last], top


def allowed(disagree: IntArray, n: int, pi: float, bound: Bound) -> BoolArray:
    """Czy disagree niezgodnych z n spełnia zgodność >= pi: punktowo albo (bound="cp") przez
    jednostronną górną granicę Cloppera-Pearsona odsetka niezgodnych na poziomie CP_LEVEL."""
    disagree = np.asarray(disagree)
    if bound == "point":
        return disagree <= (1 - pi) * n + 1e-9
    upper = np.where(disagree < n,
                     beta_dist.ppf(CP_LEVEL, disagree + 1, np.maximum(n - disagree, 1)), 1.0)
    return upper <= 1 - pi


def choose_beta(values: FloatArray, disagree: IntArray, top: float, n: int, pi: float,
                bound: Bound = "point") -> float:
    """beta z krzywej change_points dla n próbek: największa, przy której zgodność spełnia
    allowed dla niej i każdej mniejszej, czyli tuż pod pierwszym złym progiem; gdy żaden
    próg nie jest zły - tuż nad top (dalej nic się nie zmienia). Krzywa nie musi być
    monotoniczna; warunek "dla każdej mniejszej" nie pozwala trafić na przypadkowy dobry
    punkt za złym. EDGE_SLACK trzyma wynik z dala od progu, żeby zaokrąglenia w regule
    stopu nie decydowały o stanach leżących dokładnie na nim. 0 (nigdy nie stopuje), gdy
    warunku nie spełnia nawet zbiór bez stopów (bound="cp", małe n) albo nikt nie stopuje."""
    if not allowed(0, n, pi, bound) or top == -np.inf:
        return 0.0
    bad = np.flatnonzero(~allowed(disagree, n, pi, bound))
    if len(bad) == 0:
        return top * (1 + EDGE_SLACK)
    return float(values[bad[0]]) / (1 + EDGE_SLACK)


def calibrate_beta(ordered: IntArray, l: int, pi: float, bound: Bound = "point",
                   table: FloatArray | None = None, scale: FloatArray | None = None) -> float:
    """choose_beta dla krzywej change_points trajektorii ordered (T, n) (table, scale: soft
    voting)."""
    return choose_beta(*change_points(ordered, l, pi, table, scale), ordered.shape[1], pi,
                       bound)


class SoftmaxStop(SequentialPruning):
    """Stop, gdy softmax(beta * głosy) daje liderowi prawdopodobieństwo >= pi.
    beta=None: beta kalibrowana (choose_beta) na trajektoriach z urn o składzie głosów
    out-of-bag (urn_trajectories) albo (calib="val") na predykcjach na zbiorze walidacyjnym,
    w tej samej kolejności drzew co predykcja.
    beta=liczba: stała odwrotność temperatury bez kalibracji (beta=1 to zwykły softmax
    licznika głosów; dla dwóch klas stop przy przewadze >= logit(pi)).
    voting="soft" (sugestia własna): "głosy" to sumy prawdopodobieństw klas z liści drzew,
    predykcja = ich argmax (przybliżenie rf.predict), a kalibracja szuka zgodności z soft
    votingiem wszystkich drzew: trajektorie z urn liści out-of-bag (urn_leaf_trajectories)
    albo z liści na zbiorze walidacyjnym."""

    SUFFIXES: ClassVar[dict[str, Suffix]] = {"calib": CALIB_SUFFIX,
                                             "bound": {"point": "", "cp": "_cp"},
                                             "voting": {"hard": "", "soft": "_soft"}}
    inv_temp: float             # beta używana w predykcji (podana albo z kalibracji)
    _weights: FloatArray        # _weights[d] = exp(-inv_temp d), d = 0..T
    _limit: float               # 1 / pi

    def __init__(self, pi: float = 0.99, beta: float | None = None, calib: Calib = "oob",
                 n_calib: int | None = 20000, bound: Bound = "point",
                 voting: Voting = "hard", name: str | None = None, order: Order = "fixed",
                 seed: int | None = None) -> None:
        owner = type(self).__name__
        check_pi(owner, pi, lower=0.5)
        if pi == 1:
            raise ValueError(f"{owner}: pi must be < 1, a softmax probability never reaches 1")
        check_choice(owner, "calib", calib, CALIBS)
        check_choice(owner, "bound", bound, BOUNDS)
        check_choice(owner, "voting", voting, VOTINGS)
        if beta is not None:
            if not beta > 0:
                raise ValueError(f"{owner}: beta must be > 0, got {beta}")
            if calib != "oob" or bound != "point":
                raise ValueError(f"{owner}: calib and bound are used only with beta=None "
                                 f"(calibrated temperature)")
        self.pi, self.beta, self.calib, self.n_calib, self.bound = pi, beta, calib, n_calib, bound
        self.voting = voting
        super().__init__(name, order=order, seed=seed)

    def _default_name(self) -> str:
        fixed = "" if self.beta is None else f"_b{self.beta:g}"
        suffix = self._suffix('calib', 'bound', 'voting', 'order')
        return f"SOFTMAX_pi{pi_tag(self.pi)}{fixed}{suffix}"

    def _fit(self, data: FitData) -> None:
        super()._fit(data)
        if self.voting == "soft":
            self._require_trees("voting='soft'")
        self.inv_temp = float(self.beta) if self.beta is not None else self._calibrate(data)
        # exp(-beta d) dla przewag d = 0..T: reguła bez exp w predykcji
        self._weights = np.exp(-self.inv_temp * np.arange(self.T + 1))
        self._limit = 1 / self.pi

    def _calibrate(self, data: FitData) -> float:
        """beta z trajektorii kalibracyjnych (T, n). Out-of-bag: losowe z urn
        (urn_trajectories), bo próbce brakuje ok. 63% głosów, a ucięta trajektoria zawyża
        zgodność; kolejność drzew nie gra wtedy roli. calib="val": prawdziwe predykcje drzew
        w kolejności odpytywania (order="random": każda próbka osobno). Losowanie z własnego
        generatora (CALIB_SEED), żeby nie zmieniać strumienia self.rng, którego używa
        predykcja. Krzywa zależy tylko od trajektorii (i tabeli liści, poprawki rozrzutu),
        l i pi, więc warianty różniące się bound albo order (przy OOB) liczą ją raz na las
        (forest_memo)."""
        ordered, table, scale = self._trajectories(data, np.random.default_rng(CALIB_SEED))
        key = ("softmax_curve", self.l, self.pi, *array_key(ordered))
        if table is not None:
            key += ("soft", *array_key(table))
        if scale is not None:
            key += ("scale", *array_key(scale))
        curve = forest_memo(self.rf, key,
                            lambda: change_points(ordered, self.l, self.pi, table, scale))
        return choose_beta(*curve, ordered.shape[1], self.pi, self.bound)

    def _trajectories(self, data: FitData, rng: np.random.Generator
                      ) -> tuple[IntArray, FloatArray | None, FloatArray | None]:
        """(ordered (T, n), table, scale): trajektorie kalibracji dla change_points; table=None
        przy hard votingu (ordered to indeksy klas), przy soft tabela rozkładów klas liści;
        scale: poprawka rozrzutu urn liści out-of-bag (urn_scale), inaczej None."""
        if self.voting == "soft":
            ids, table = calibration_leaf_ids(self.rf, self.calib, data, self.n_calib,
                                              self.name)
            if self.calib == "oob":
                return (urn_leaf_trajectories(ids, self.T, rng), table,
                        urn_scale(ids, self.T))
            return self._in_order(ids, rng), table, None
        if self.calib == "oob":
            votes = nonempty_votes(calibration_votes(self.rf, "oob", data, self.n_calib,
                                                     self.name))
            return urn_trajectories(votes, self.T, rng), None, None
        pred = val_predictions(self.rf, data.val(self.name, VAL_PURPOSE), self.n_calib)
        return self._in_order(pred, rng), None, None

    def _in_order(self, per_tree: IntArray, rng: np.random.Generator) -> IntArray:
        """Wiersze per_tree (drzewa w kolejności rf.estimators_) w kolejności odpytywania:
        tree_ids, a przy order="random" osobna permutacja każdej kolumny (próbki)."""
        return (rng.permuted(per_tree, axis=0) if self.order == "random"
                else per_tree[self.tree_ids])

    def _stop_batch(self, votes: IntArray) -> BoolArray:
        """softmax(beta * votes) daje liderowi >= pi <=> sum_j exp(-beta (v_lider - v_j))
        <= 1 / pi (składnik lidera to 1; remis lidera daje drugą jedynkę, więc nigdy nie
        stopuje)."""
        lead = votes.max(axis=1, keepdims=True)
        return self._weights[lead - votes].sum(axis=1) <= self._limit

    def _stop_one(self, votes: IntArray) -> bool:
        return bool(self._weights[votes.max() - votes].sum() <= self._limit)

    # --- voting="soft": "głosy" to sumy prawdopodobieństw klas (n, l), więc predict_batch
    # (argmax) i predict_proba_batch (podział przez n_used) z SequentialPruning działają bez
    # zmian. Przewagi są rzeczywiste, więc reguła liczy exp zamiast tablicy _weights.

    def _soft_stop(self, S: FloatArray) -> BoolArray:
        """Reguła _stop_batch dla sum prawdopodobieństw S (n, l). Przewagi lidera są >= 0,
        więc każdy składnik exp(-beta * przewaga) leży w (0, 1]: bez przepełnienia."""
        lead = S.max(axis=1, keepdims=True)
        return np.exp(-self.inv_temp * (lead - S)).sum(axis=1) <= self._limit

    def _votes_batch(self, X: Features) -> tuple[NDArray[Any], IntArray]:
        if self.voting == "hard":
            return super()._votes_batch(X)
        out = np.empty((len(X), self.l))
        S = np.zeros((len(X), self.l))              # sumy próbek aktywnych
        active = ActiveSet(self, X, proba=True)
        for k in range(self.T):
            S += active.predict(k)
            stop = self._soft_stop(S)
            if stop.any():
                out[active.idx[stop]] = S[stop]
                S, = active.drop(stop, k, S)
                if not active:
                    break
        out[active.idx] = S
        return out, active.n_used

    def _votes_one(self, x: Features) -> tuple[NDArray[Any], int]:
        if self.voting == "hard":
            return super()._votes_one(x)
        S = np.zeros(self.l)
        for k, tree in enumerate(self._trees_for_one()):
            S += tree.predict_proba(x)[0]
            if self._soft_stop(S[None])[0]:
                break
        return S, k + 1
