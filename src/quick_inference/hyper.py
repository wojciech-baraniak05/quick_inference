"""HYPER: instance-based pruning z a priori rozkładu głosów szacowanym z danych
(Soto, Suárez, Martínez-Muñoz, "An urn model for majority voting in classification
ensembles", NIPS 2016). Opis: docs/metody/Metoda HYPER.md, kod: docs/kod/methods/hyper.md."""
from itertools import permutations
from typing import ClassVar, Literal, get_args

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import uniform_filter

from .base import FitData, SequentialPruning, top_votes
from .calib_data import calibration_votes
from .memo import array_key, forest_memo
from .params import check_choice, check_multiclass, check_pi, multiclass_suffix, pi_tag, top_k
from .types import (CALIBS, CALIB_SUFFIX, BoolArray, Calib, FloatArray, IntArray, Multiclass,
                    Order, Suffix)

# największa dopuszczalna liczba komórek (T+1)^(l-1) rozkładu a priori
MAX_CELLS = 2_000_000

# wygładzanie a priori: "mean" jak w kodzie autorów | "mass" sugestia własna (smooth_valid)
SmoothMode = Literal["mean", "mass"]
SMOOTH_MODES: tuple[SmoothMode, ...] = get_args(SmoothMode)

# wagi próbek w a priori: "none" jak w artykule | "balanced" sugestia własna (leader_weights)
PriorBalance = Literal["none", "balanced"]
PRIOR_BALANCES: tuple[PriorBalance, ...] = get_args(PriorBalance)

# rywale lidera przy multiclass=k: "anonymous" uogólnienie "pair" (a priori per klasa lidera,
# rywale bez tożsamości) | "identified" osobne a priori dla każdego podzbioru k klas
Rivals = Literal["anonymous", "identified"]
RIVALS: tuple[Rivals, ...] = get_args(Rivals)


def _nonempty_votes(votes: ArrayLike) -> IntArray:
    votes = np.asarray(votes)
    votes = votes[votes.sum(axis=1) > 0]
    if len(votes) == 0:
        raise ValueError("no votes to estimate the prior (no out-of-bag or validation samples)")
    return votes


def leader_weights(votes: IntArray, balance: PriorBalance = "none") -> FloatArray:
    """Waga każdej próbki w histogramie a priori: "none" - 1, "balanced" - 1 / liczba
    próbek o tej samej klasie prowadzącej (argmax głosów), więc gwarancja pi jest średnią po
    klasach, a nie po próbkach (chroni klasę rzadką; docs/kod/methods/hyper.md)."""
    if balance == "none":
        return np.ones(len(votes))
    leader = votes.argmax(axis=1)
    return 1.0 / np.bincount(leader)[leader]


def urn_composition(votes: IntArray, T: int) -> IntArray:
    """Głosy (n, l) przeskalowane do T drzew; metoda największych reszt daje sumę dokładnie T."""
    l = votes.shape[1]
    ideal = T * votes / votes.sum(axis=1, keepdims=True)
    comp = np.floor(ideal).astype(int)
    n_missing = T - comp.sum(axis=1)                            # 0..l-1 głosów do rozdania
    by_remainder = np.argsort(comp - ideal, axis=1, kind="stable")  # największe reszty najpierw
    comp[np.arange(len(comp))[:, None], by_remainder] += np.arange(l) < n_missing[:, None]
    return comp


def smooth_valid(hist: FloatArray, valid: BoolArray, size: int | tuple[int, ...],
                 mode: SmoothMode = "mean") -> FloatArray:
    """Wygładzanie histogramu oknem obciętym do komórek valid (dopełnianie zerami zaniżałoby
    składy przy brzegu, czyli lasy bliskie jednomyślności). mode="mean": suma w oknie / liczba
    dozwolonych komórek okna, jak smooth_matrix w kodzie autorów (przy brzegu część masy
    ginie). mode="mass" (sugestia własna): każda komórka rozdziela swoją masę po równo między
    dozwolone komórki okna, więc suma histogramu się nie zmienia (docs/kod/methods/hyper.md)."""
    # uniform_filter z mode="constant" to suma w oknie / rozmiar okna, więc count to
    # odsetek dozwolonych komórek okna, a rozmiar okna skraca się w obu wzorach
    count = uniform_filter(valid.astype(float), size=size, mode="constant")
    with np.errstate(divide="ignore", invalid="ignore"):
        if mode == "mass":
            share = np.where(valid, hist / count, 0.0)          # masa na jedną komórkę okna
            smoothed = uniform_filter(share, size=size, mode="constant")
        else:
            total = uniform_filter(np.where(valid, hist, 0.0), size=size, mode="constant")
            smoothed = total / count
        smoothed = np.where(valid, smoothed, 0.0)
    # filtr potrafi zostawić wartości rzędu -1e-20 zamiast 0, a ujemne
    # "prawdopodobieństwo" daje potem nan w całej tablicy progów
    return np.clip(smoothed, 0, None)


def composition_prior(comp: IntArray, weight: FloatArray, T: int, smooth: int = 5,
                      smooth_mode: SmoothMode = "mean") -> FloatArray:
    """A priori ze składów urny comp (n, l) o sumie T i wag próbek: tablica (T+1,)^(l-1)
    indeksowana T_1..T_{l-1} (ostatnia klasa niejawna), wygładzona i znormalizowana."""
    l = comp.shape[1]
    prior = np.zeros((T + 1,) * (l - 1))
    np.add.at(prior, tuple(comp[:, :-1].T), weight)
    valid = np.indices(prior.shape).sum(axis=0) <= T            # składy możliwe: suma <= T
    if smooth and smooth > 1:
        prior = smooth_valid(prior, valid, smooth, smooth_mode)
    prior[~valid] = 0
    return prior / prior.sum()


def prior_from_votes(votes: ArrayLike, T: int, smooth: int = 5,
                     smooth_mode: SmoothMode = "mean",
                     balance: PriorBalance = "none") -> FloatArray:
    """A priori składu urny z głosów (n, l): tablica (T+1,)^(l-1) indeksowana T_1..T_{l-1}."""
    votes = _nonempty_votes(votes)
    return composition_prior(urn_composition(votes, T), leader_weights(votes, balance), T,
                             smooth, smooth_mode)


def _top_classes(votes: IntArray, k: int) -> IntArray:
    """Indeksy k klas o największej liczbie głosów (n, k), w kolejności klas; przy remisie
    wygrywa niższy indeks, więc lider (argmax) jest zawsze wśród nich."""
    return np.sort(np.argsort(-votes, axis=1, kind="stable")[:, :k], axis=1)


def topk_prior(votes: ArrayLike, T: int, k: int = 2, smooth: int = 5,
               smooth_mode: SmoothMode = "mean",
               balance: PriorBalance = "none") -> FloatArray:
    """A priori dla lidera i k - 1 anonimowych rywali (rivals="anonymous"; k = 2 to dawne
    "pair"): prior[c, T_r1, ..., T_r(k-1)] to rozkład głosów rywali klasy c w urnie złożonej
    z niej i jej rywali (T_c = T - suma: klasa c niejawna, ostatnia), z próbek, w których c jest
    wśród k klas o największej liczbie głosów. Rozkład jest symetryczny względem osi rywali.
    Klasa bez takich próbek ma rozkład jednostajny."""
    votes = _nonempty_votes(votes)
    n, l = votes.shape
    k = min(k, l)
    top = _top_classes(votes, k)
    top_v = votes[np.arange(n)[:, None], top]
    comp = urn_composition(top_v, T)
    # klasa bez głosów jest przy l > k w pierwszej k przypadkiem, więc nie trafia do histogramu
    counted = (top_v > 0) | (l == k)
    weight = leader_weights(votes, balance)

    prior = np.zeros((l, *(T + 1,) * (k - 1)))
    for j in range(k):                              # klasa c = top[:, j], rywale: reszta
        m = counted[:, j]
        np.add.at(prior, (top[m, j], *np.delete(comp[m], j, axis=1).T), weight[m])
    if k > 2:                                       # rywale anonimowi: średnia po ich kolejności
        perms = list(permutations(range(1, k)))
        prior = sum(prior.transpose(0, *p) for p in perms) / len(perms)
    valid = np.indices(prior.shape[1:]).sum(axis=0) <= T
    if smooth and smooth > 1:                       # każda klasa osobno
        prior = smooth_valid(prior, np.broadcast_to(valid, prior.shape),
                             (1, *(smooth,) * (k - 1)), smooth_mode)
    prior[:, ~valid] = 0
    total = prior.reshape(l, -1).sum(axis=1).reshape(l, *(1,) * (k - 1))
    return np.where(total > 0, prior / np.where(total > 0, total, 1), uniform_prior(T, k))


def subset_priors(votes: ArrayLike, T: int, k: int, smooth: int = 5,
                  smooth_mode: SmoothMode = "mean",
                  balance: PriorBalance = "none") -> tuple[IntArray, FloatArray]:
    """A priori dla rivals="identified": (subsets (m, k), priors (m, *(T+1,)*(k-1))), osobny
    rozkład w formacie prior_from_votes dla każdego podzbioru k klas (w kolejności klas), który
    jest pierwszą k którejś próbki; podzbiory posortowane leksykograficznie. Próbki z klasą bez
    głosów w pierwszej k (przy l > k wybraną przypadkiem) są pomijane. Wagi leader_weights
    liczone na wszystkich próbkach."""
    votes = _nonempty_votes(votes)
    n, l = votes.shape
    k = min(k, l)
    top = _top_classes(votes, k)
    top_v = votes[np.arange(n)[:, None], top]
    weight = leader_weights(votes, balance)
    keep = (top_v > 0).all(axis=1) | (l == k)
    top, top_v, weight = top[keep], top_v[keep], weight[keep]
    subsets, inverse = np.unique(top, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    comp = urn_composition(top_v, T)
    priors = np.zeros((len(subsets), *(T + 1,) * (k - 1)))
    for i in range(len(subsets)):
        m = inverse == i
        priors[i] = composition_prior(comp[m], weight[m], T, smooth, smooth_mode)
    return subsets.reshape(-1, k), priors


def uniform_prior(T: int, l: int, k: int | None = None) -> FloatArray:
    """Jednostajne a priori w formacie prior_from_votes (wszystkie składy o sumie T)
    albo, dla podanego k, w formacie topk_prior (l kopii jednostajnego a priori k klas)."""
    if k is not None:
        return np.broadcast_to(uniform_prior(T, k), (l, *(T + 1,) * (k - 1))).copy()
    prior = np.ones((T + 1,) * (l - 1))
    prior[np.indices(prior.shape).sum(axis=0) > T] = 0
    return prior / prior.sum()


def _leader(votes: IntArray) -> tuple[IntArray, IntArray, IntArray]:
    """Dla votes (n, l): indeks klasy prowadzącej (remis -> niższy indeks), jej głosy
    oraz głosy pozostałych klas (n, l-1) w kolejności klas."""
    l = votes.shape[1]
    rows = np.arange(len(votes))
    c = votes.argmax(axis=1)
    cols = np.arange(l - 1) + (np.arange(l - 1) >= c[:, None])      # wszystkie poza c
    return c, votes[rows, c], votes[rows[:, None], cols]


def hyper_table(prior: FloatArray, pi: float) -> IntArray:
    """threshold[c, <głosy pozostałych klas>] = najmniejsza liczba głosów klasy prowadzącej c,
    od której P*(t, T) >= pi. Pełny zespół zgadza się z liderem tylko wtedy, gdy lider ma w nim
    ściśle najwięcej głosów (remis to niezgodność, jak w IB pruning)."""
    l, T = prior.ndim + 1, prior.shape[0] - 1
    shape = prior.shape
    index = np.indices(shape)                                   # index[i] = t_{i+1} komórki
    total_nd = index.sum(axis=0)
    grid = index.reshape(l - 1, -1)                             # t_1..t_{l-1} każdej komórki
    total = grid.sum(axis=0)

    # G[c] = g_c, G[l] = h, gdzie h(t) = P(po s zapytaniach liczby głosów to t), a g_c(t) to
    # ta sama wielkość ograniczona do składów, w których wygrywa klasa c. Są to zwykłe
    # prawdopodobieństwa (suma h po warstwie = 1), więc nie ma czego skalować ani czym
    # przepełnić. Warstwa T: h = a priori.
    last = T - total
    comp = np.vstack([grid, np.maximum(last, 0)])
    h = np.where(last >= 0, prior.ravel(), 0.0)
    by_votes = np.sort(comp, axis=0)
    strict = by_votes[-1] > by_votes[-2]                        # zwycięzca bez remisu
    G = np.zeros((l + 1, h.size))
    G[comp.argmax(axis=0)[strict], np.flatnonzero(strict)] = h[strict]
    G[l] = h
    G = G.reshape(l + 1, *shape)

    threshold = np.zeros((l, *shape), dtype=np.min_scalar_type(T + 1))
    for s in range(T - 1, 0, -1):
        # stan t po s zapytaniach powstaje ze stanu t + e_i po s + 1 zapytaniach, gdy ostatnie
        # zapytane drzewo głosowało na klasę i: szansa (t_i + 1) / (s + 1).
        # Liczymy tylko komórki o indeksach <= s + 1: dalsze mają sumę > s + 1 i są już zerami
        box = (slice(0, s + 2),) * (l - 1)
        old = G[(slice(None), *box)]
        new_G = old * (s - total_nd[box] + 1)                   # i = ostatnia klasa
        for i in range(1, l):                                   # i - 1 = klasa osi i
            dst, src = [slice(None)] * l, [slice(None)] * l
            dst[i], src[i] = slice(0, -1), slice(1, None)
            new_G[tuple(dst)] += old[tuple(src)] * index[i - 1][box][tuple(src[1:])]
        new_G /= s + 1
        new_G[:, total_nd[box] > s] = 0                         # stany spoza warstwy s
        G[(slice(None), *box)] = new_G
        G = G.reshape(l + 1, -1)

        cells = np.flatnonzero(total <= s)
        c, top, rest = _leader(np.column_stack([grid[:, cells].T, s - total[cells]]))
        g, h = G[c, cells], G[l, cells]
        decided = top - rest.max(axis=1) > T - s                # reszta głosów nic nie zmieni
        undecided = ~(decided | ((h > 0) & (g >= pi * h)))
        np.maximum.at(threshold, (c[undecided], *rest[undecided].T), top[undecided] + 1)
        G = G.reshape(l + 1, *shape)
    return threshold


def topk_table(prior: FloatArray, pi: float) -> IntArray:
    """Dla a priori z topk_prior: threshold[c, t_r1, ..., t_r(k-1)] = najmniejsza liczba głosów
    lidera c, od której przy tych głosach rywali P*(t, T) >= pi w urnie c i jej rywali."""
    k = prior.ndim
    # klasa c jest w urnie ostatnia: przy remisie w głosach liderem jest dla hyper_table
    # klasa o niższym indeksie, więc tablica klasy c zaczyna się od ścisłej przewagi
    threshold = np.stack([hyper_table(p, pi)[k - 1] for p in prior])
    # przy remisie w głosach lider nie jest wyznaczony, więc stop wymaga t_1 > max rywali
    lead = np.indices(prior.shape[1:]).max(axis=0) + 1
    return np.maximum(threshold, lead.astype(threshold.dtype))


def subset_tables(priors: FloatArray, pi: float, T: int, k: int) -> IntArray:
    """Tablice hyper_table dla a priori z subset_priors, kształt (m + 1, k, *(T+1,)*(k-1));
    ostatnia, z jednostajnego a priori (reguła IB), jest dla podzbiorów nieobecnych w danych
    kalibracji."""
    uniform = hyper_table(uniform_prior(T, k), pi)
    return np.stack([*(hyper_table(p, pi) for p in priors), uniform])


def stop_hyper(votes: IntArray, threshold: IntArray) -> BoolArray:
    c, top, rest = _leader(votes)
    return top >= threshold[(c, *rest.T)]


def stop_hyper_top(votes: IntArray, threshold: IntArray, k: int) -> BoolArray:
    """Reguła topk_table: lider = argmax głosów, rywale = k - 1 kolejnych największych liczb
    głosów (tablica jest symetryczna względem rywali, czytana dla nich malejąco)."""
    t = top_votes(votes, k)
    return t[:, 0] >= threshold[(votes.argmax(axis=1), *t[:, 1:].T)]


def subset_keys(subsets: IntArray, l: int) -> IntArray:
    """Klucz podzbioru klas (posortowanego rosnąco) jako liczba w systemie o podstawie l;
    dla podzbiorów posortowanych leksykograficznie klucze są rosnące."""
    powers = np.int64(l) ** np.arange(subsets.shape[1] - 1, -1, -1, dtype=np.int64)
    return subsets.astype(np.int64) @ powers


def stop_hyper_subsets(votes: IntArray, threshold: IntArray, keys: IntArray,
                       k: int) -> BoolArray:
    """Reguła subset_tables: tablica podzbioru k klas o największej liczbie głosów (klucz
    spoza keys -> ostatnia, jednostajna), w niej lider i pozostałe klasy w kolejności klas."""
    top = _top_classes(votes, k)
    key = subset_keys(top, votes.shape[1])
    table = np.full(len(votes), len(keys))
    if len(keys):
        idx = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
        table = np.where(keys[idx] == key, idx, table)
    c, top_v, rest = _leader(votes[np.arange(len(votes))[:, None], top])
    return top_v >= threshold[(table, c, *rest.T)]


class Urn:
    """Rodzaj a priori HYPER (strategia): jak z głosów kalibracji powstaje a priori, jak
    wygląda jednostajne a priori w tym samym formacie, jaka tablica progów z niego wynika
    i jak głosy wskazują komórkę tablicy. Podklasy: FullUrn, TopKUrn, SubsetUrn."""

    kind: ClassVar[str]

    def __init__(self, T: int, l: int, k: int) -> None:
        self.T, self.l, self.k = T, l, k

    def prior(self, votes: IntArray, smooth: int, smooth_mode: SmoothMode,
              balance: PriorBalance) -> FloatArray:
        raise NotImplementedError

    def uniform(self) -> FloatArray:
        raise NotImplementedError

    def table(self, prior: FloatArray, pi: float) -> IntArray:
        raise NotImplementedError

    def stop(self, votes: IntArray, threshold: IntArray) -> BoolArray:
        raise NotImplementedError

    def stop_one(self, votes: IntArray, threshold: IntArray) -> bool:
        raise NotImplementedError


class FullUrn(Urn):
    """multiclass="full": urna wszystkich l klas (k = l)."""

    kind = "full"

    def prior(self, votes: IntArray, smooth: int, smooth_mode: SmoothMode,
              balance: PriorBalance) -> FloatArray:
        return prior_from_votes(votes, self.T, smooth, smooth_mode, balance)

    def uniform(self) -> FloatArray:
        return uniform_prior(self.T, self.l)

    def table(self, prior: FloatArray, pi: float) -> IntArray:
        return hyper_table(prior, pi)

    def stop(self, votes: IntArray, threshold: IntArray) -> BoolArray:
        return stop_hyper(votes, threshold)

    def stop_one(self, votes: IntArray, threshold: IntArray) -> bool:
        c = int(votes.argmax())
        return bool(votes[c] >= threshold[(c, *np.delete(votes, c))])


class TopKUrn(Urn):
    """multiclass=k, rivals="anonymous": lider i k - 1 anonimowych rywali, a priori osobno
    dla każdej klasy lidera."""

    kind = "anonymous"

    def prior(self, votes: IntArray, smooth: int, smooth_mode: SmoothMode,
              balance: PriorBalance) -> FloatArray:
        return topk_prior(votes, self.T, self.k, smooth, smooth_mode, balance)

    def uniform(self) -> FloatArray:
        return uniform_prior(self.T, self.l, self.k)

    def table(self, prior: FloatArray, pi: float) -> IntArray:
        return topk_table(prior, pi)

    def stop(self, votes: IntArray, threshold: IntArray) -> BoolArray:
        return stop_hyper_top(votes, threshold, self.k)

    def stop_one(self, votes: IntArray, threshold: IntArray) -> bool:
        c = int(votes.argmax())
        rivals = np.sort(votes)[::-1][1:self.k]
        return bool(votes[c] >= threshold[(c, *rivals)])


class SubsetUrn(Urn):
    """multiclass=k, rivals="identified": osobne a priori dla każdego podzbioru k klas
    z danych kalibracji; prior() ustala też te podzbiory (subsets) i ich klucze (keys)."""

    kind = "identified"
    subsets: IntArray           # podzbiory klas kolejnych tablic (m, k)
    keys: IntArray              # ich klucze subset_keys, rosnąco

    def prior(self, votes: IntArray, smooth: int, smooth_mode: SmoothMode,
              balance: PriorBalance) -> FloatArray:
        self.subsets, priors = subset_priors(votes, self.T, self.k, smooth, smooth_mode,
                                             balance)
        self.keys = subset_keys(self.subsets, self.l)
        return priors

    def uniform(self) -> FloatArray:
        return uniform_prior(self.T, self.k)        # to samo dla każdego podzbioru

    def table(self, prior: FloatArray, pi: float) -> IntArray:
        return subset_tables(prior, pi, self.T, self.k)

    def stop(self, votes: IntArray, threshold: IntArray) -> BoolArray:
        return stop_hyper_subsets(votes, threshold, self.keys, self.k)

    def stop_one(self, votes: IntArray, threshold: IntArray) -> bool:
        return bool(self.stop(votes[None, :], threshold)[0])


# rywale przy multiclass = k -> rodzaj urny
URNS: dict[Rivals, type[Urn]] = {"anonymous": TopKUrn, "identified": SubsetUrn}


class Hyper(SequentialPruning):
    """Instance-based pruning z a priori rozkładu głosów szacowanym z głosów out-of-bag
    (calib="val": z głosów na zbiorze walidacyjnym).
    multiclass=k ("pair" = 2): tablice dla lidera i k - 1 najsilniejszych rywali, bez limitu
    liczby klas lasu; rivals: rywale anonimowi (topk_prior) albo z tożsamością klas
    (subset_priors, liczy się długo). smooth_mode (smooth_valid) i prior_balance
    (leader_weights): warianty a priori."""

    SUFFIXES: ClassVar[dict[str, Suffix]] = {
        "multiclass": multiclass_suffix,
        "rivals": {"anonymous": "", "identified": "_id"},
        "smooth_mode": {"mean": "", "mass": "_mass"},
        "prior_balance": {"none": "", "balanced": "_bal"},
        "calib": CALIB_SUFFIX,
    }
    pi: float
    prior: FloatArray
    threshold: IntArray
    k: int                      # liczba klas tablicy (l dla multiclass="full")
    urn: Urn                    # rodzaj a priori i tablicy (multiclass, rivals)

    def __init__(self, pi: float = 0.99, n_prior: int | None = 20000, smooth: int = 5,
                 name: str | None = None, order: Order = "fixed", seed: int | None = None,
                 multiclass: Multiclass = "full", calib: Calib = "oob",
                 smooth_mode: SmoothMode = "mean", prior_balance: PriorBalance = "none",
                 rivals: Rivals = "anonymous") -> None:
        owner = type(self).__name__
        check_pi(owner, pi)
        check_choice(owner, "prior_balance", prior_balance, PRIOR_BALANCES)
        check_multiclass(owner, multiclass)
        check_choice(owner, "rivals", rivals, RIVALS)
        if multiclass == "full" and rivals != "anonymous":
            raise ValueError(f'{owner}: rivals applies to multiclass = k or "pair"; '
                             f'multiclass = "full" already keeps every class')
        check_choice(owner, "calib", calib, CALIBS)
        check_choice(owner, "smooth_mode", smooth_mode, SMOOTH_MODES)
        self.pi, self.n_prior, self.smooth, self.multiclass = pi, n_prior, smooth, multiclass
        self.calib, self.smooth_mode, self.prior_balance = calib, smooth_mode, prior_balance
        self.rivals = rivals
        super().__init__(name, order=order, seed=seed)

    def _default_name(self) -> str:
        return f"HYPER_pi{pi_tag(self.pi)}{self._variant_suffix()}"

    def _variant_suffix(self) -> str:
        """Przyrostki nazwy wspólne z Own."""
        return self._suffix("multiclass", "rivals", "smooth_mode", "prior_balance", "calib",
                            "order")

    def _adjust_prior(self, prior: FloatArray) -> FloatArray:
        """A priori użyte do tablicy progów; podklasa może zmienić oszacowanie z głosów."""
        return prior

    def _fit(self, data: FitData) -> None:
        super()._fit(data)
        k = top_k(self.multiclass, self.l)
        self.k = self.l if k is None else k
        if (self.T + 1) ** (self.k - 1) > MAX_CELLS:
            what = "l" if k is None else "k"
            raise ValueError(f"{self.name}: T={self.T}, {what}={self.k} gives too many states "
                             f"((T+1)^({what}-1) > {MAX_CELLS}); reduce n_trees or set a "
                             f"smaller multiclass (e.g. 2)")
        urn_type = FullUrn if self.multiclass == "full" else URNS[self.rivals]
        self.urn = urn_type(self.T, self.l, self.k)
        votes = calibration_votes(self.rf, self.calib, data, self.n_prior, self.name)
        self.prior = self._adjust_prior(
            self.urn.prior(votes, self.smooth, self.smooth_mode, self.prior_balance))
        # tablica zależy tylko od rodzaju, a priori i pi: warianty o tym samym a priori (np. OWN
        # z glee i bez) dzielą jedną tablicę tego lasu
        key = ("hyper_table", self.urn.kind, self.pi, self.T, self.k, *array_key(self.prior))
        self.threshold = forest_memo(self.rf, key, lambda: self.urn.table(self.prior, self.pi))

    def _stop_batch(self, votes: IntArray) -> BoolArray:
        return self.urn.stop(votes, self.threshold)

    def _stop_one(self, votes: IntArray) -> bool:
        return self.urn.stop_one(votes, self.threshold)
