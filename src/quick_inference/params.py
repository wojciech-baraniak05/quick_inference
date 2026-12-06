"""Walidacja parametrów konstruktorów i składniki domyślnych nazw metod
(opis: docs/kod/methods/params.md)."""
from typing import Any

import numpy as np

from .types import Multiclass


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
