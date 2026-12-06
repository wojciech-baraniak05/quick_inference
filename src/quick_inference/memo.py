"""Wyniki pośrednie liczone raz na las i wspólne dla jego metod (opis: docs/kod/methods/memo.md)."""
import hashlib
from collections.abc import Callable, Hashable
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
from numpy.typing import ArrayLike

from .types import Forest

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
