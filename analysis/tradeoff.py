"""Porównanie metod przy tej samej zgodności z pełnym lasem (opis: docs/kod/analysis/tradeoff.md).

Metody mają różne gwarancje: ib_reg i glee_reg trzymają pi dla każdej próbki, own_reg
średnio, a k w MARGIN nie jest w ogóle związane z pi. Porównanie liczby drzew przy tym samym
pi jest więc nieuczciwe. Tutaj każda rodzina metod (ta sama metoda dla kilku pi albo k)
daje krzywą koszt - zgodność, a porównuje się koszt potrzebny do osiągnięcia zadanej
zgodności, odczytany z krzywej przez interpolację."""
import json
import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

# parametry, po których rodzina tworzy krzywą (pozostałe parametry metody są w rodzinie stałe)
CURVE_PARAMS = ("pi", "k")
# to samo w nazwie metody: _pi<poziom> albo _k<k> (wiersze bez kolumny params, starsze pliki)
TUNING = re.compile(r"_(pi|k)-?[0-9.]+(?=_|$)")
COSTS = ("trees_frac", "ms_per_sample")


def method_family(name: str) -> str | None:
    """Nazwa metody bez parametru krzywej, np. IBREG_pi98_ds0.05 -> IBREG_ds0.05,
    MARGIN_k0.5_val -> MARGIN_val; None dla metod bez pi ani k (odniesienia)."""
    family, n = TUNING.subn("", name)
    return family if n else None


def _params(value: object) -> dict:
    return json.loads(value) if isinstance(value, str) and value else {}


def family_key(name: str, method_type: object = None, params: object = None) -> str | None:
    """Tożsamość rodziny metody: typ metody i wszystkie jej parametry poza pi i k (kolumny
    method_type i params pliku wyników); None dla metod bez pi ani k (odniesienia). Wiersz bez
    zapisanych parametrów (starszy plik) dostaje rodzinę z nazwy (method_family)."""
    p = _params(params)
    if not p:
        return method_family(name)
    if all(p.get(c) is None for c in CURVE_PARAMS):
        return None
    rest = {k: v for k, v in p.items() if k not in CURVE_PARAMS}
    return f"{method_type}{json.dumps(rest, sort_keys=True)}"


def families(df: pd.DataFrame) -> pd.Series:
    """Nazwa rodziny każdego wiersza (kolumny method i, jeśli są, method_type i params).
    Wiersze łączy family_key, czyli parametry, a nie nazwa; nazwą rodziny jest czytelne
    method_family nazwy pierwszej metody rodziny (gdy nazwa nie ma _pi / _k: typ metody),
    z dopiskiem ~2, ~3..., gdy różne rodziny dałyby tę samą nazwę."""
    types = df["method_type"] if "method_type" in df else pd.Series(None, index=df.index)
    params = df["params"] if "params" in df else pd.Series(None, index=df.index)
    labels: dict[str, str] = {}
    used: set[str] = set()
    out = []
    for name, mtype, par in zip(df["method"], types, params):
        key = family_key(name, mtype, par)
        if key is not None and key not in labels:
            base = method_family(name) or str(mtype)
            label, n = base, 1
            while label in used:
                n += 1
                label = f"{base}~{n}"
            labels[key] = label
            used.add(label)
        out.append(None if key is None else labels[key])
    return pd.Series(out, index=df.index, dtype=object)


def frontier(agree: Sequence[float], cost: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Punkty niezdominowane (mniejszy koszt i większa zgodność), rosnąco w obu."""
    order = np.argsort(np.asarray(cost, dtype=float), kind="stable")
    a, c = np.asarray(agree, dtype=float)[order], np.asarray(cost, dtype=float)[order]
    keep = np.r_[True, a[1:] > np.maximum.accumulate(a)[:-1]]
    return a[keep], c[keep]


def cost_at(target: float, agree: Sequence[float], cost: Sequence[float]) -> tuple[float, str]:
    """(koszt, status) osiągnięcia zgodności target na krzywej frontier:
    "interp" - interpolacja liniowa między sąsiednimi punktami,
    "<=" - już najtańszy punkt ma zgodność >= target (koszt to górna granica),
    "unreachable" - żaden punkt nie osiąga target (koszt NaN)."""
    a, c = frontier(agree, cost)
    if len(a) == 0 or a[-1] < target:
        return float("nan"), "unreachable"
    if a[0] >= target:
        return float(c[0]), "<="
    return float(np.interp(target, a, c)), "interp"


def at_agreement(m: pd.DataFrame, target: float, by: Sequence[str] = ("dataset",),
                 mode: str = "batch", agree: str = "agree_full",
                 costs: Sequence[str] = COSTS) -> pd.DataFrame:
    """Koszt każdej rodziny metod przy zgodności target, wiersz na (by..., family).
    m: metryki z compute_metrics; punkty krzywej to metody rodziny uśrednione po seedach.
    Rodziny według parametrów metod (families), nie według nazw."""
    df = m[m["mode"] == mode].copy()
    df["family"] = families(df)
    df = df[df["family"].notna() & df[agree].notna()]
    costs = [c for c in costs if c in df.columns]
    points = (df.groupby([*by, "family", "method"], sort=False, dropna=False)
              [[agree, *costs]].mean().reset_index())
    rows = []
    for key, g in points.groupby([*by, "family"], sort=False, dropna=False):
        row = dict(zip([*by, "family"], key if isinstance(key, tuple) else (key,)))
        row.update(n_points=len(g), agree_min=g[agree].min(), agree_max=g[agree].max())
        for i, c in enumerate(costs):           # status według pierwszego kosztu
            value, status = cost_at(target, g[agree], g[c])
            row[c] = value
            if i == 0:
                row["status"] = status
        rows.append(row)
    return pd.DataFrame(rows)
