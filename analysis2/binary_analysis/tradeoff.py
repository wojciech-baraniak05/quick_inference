"""Wykres kompromisu: oszczędność drzew (WR) a zgodność z pełnym lasem, osobno dla metod
z parametrem pi i bez niego (MARGIN, MARGIN_WC).

    python -m analysis2.binary_analysis            # najpierw analiza (S4_sensitivity.csv)
    python -m analysis2.binary_analysis.tradeoff   # -> data/plots/binary_tradeoff_*.{pdf,png}

Punkt = metoda uśredniona po zbiorach (las domyślny), te same liczby co w S4_sensitivity.csv.
Napisy na wykresach są po polsku, bo trafiają do pracy."""
import matplotlib

matplotlib.use("Agg")                               # tylko zapis do plików, bez okna

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter

from analysis2.binary_analysis.data import FAMILY_ORDER, METHODS
from benchmark.paths import PLOTS_DIR, RESULTS_DIR

SOURCE = RESULTS_DIR / "analysis2" / "binary" / "S4_sensitivity.csv"
WR, AGREE = "wr_mean [%]", "agree_mean [%]"
# metoda -> (podpis, przesunięcie podpisu od punktu w pt)
LABELS = {
    "IB_pi98": ("IB", (-9, 3)),
    "HYPER_pi98": ("HYPER", (9, 0)),
    "HYPER_pi98_bal": ("HYPER bal.", (-9, 0)),
    "OWN_lam0.25_pi98": (r"OWN $\lambda$ = 0,25", (9, 3)),
    "OWN_lam0.5_pi98": (r"OWN $\lambda$ = 0,5", (9, 1)),
    "OWN_lam0.75_pi98": (r"OWN $\lambda$ = 0,75", (9, 0)),
    "GLEE_pi98": ("GLEE", (9, 0)),
    "MARGIN_k-1": (r"MARGIN $k$ = −1", (-9, -5)),
    "MARGIN_k0": (r"MARGIN $k$ = 0", (9, 2)),
    "MARGIN_k1": (r"MARGIN $k$ = 1", (9, 2)),
    "MARGIN_k2": (r"MARGIN $k$ = 2", (9, 2)),
    "MARGINWC_k2_norm": ("MARGIN WC", (-9, 0)),
    "SOFTMAX_pi98": ("SOFTMAX", (-9, 0)),
}
# kolor i znacznik = rodzina (kolory jak w view.py)
COLORS = dict(zip(FAMILY_ORDER, plt.get_cmap("tab10").colors))
MARKERS = dict(zip(FAMILY_ORDER, "osD^PvXp"))
# rodziny z jednym zmienianym parametrem (lambda, k): warianty połączone linią
SWEEPS = ["OWN", "MARGIN"]


def load() -> pd.DataFrame:
    """Wiersz na metodę z METHODS (średnie po zbiorach). Brak pliku albo metody = błąd."""
    if not SOURCE.exists():
        raise SystemExit(f"{SOURCE} not found: run python -m analysis2.binary_analysis first")
    table = pd.read_csv(SOURCE, encoding="utf-8-sig").set_index("method")
    if missing := [m for m in METHODS if m not in table.index or m not in LABELS]:
        raise SystemExit(f"methods missing from {SOURCE.name} or LABELS: {missing}")
    return table.loc[METHODS]


def draw(ax: Axes, table: pd.DataFrame) -> None:
    """Punkty metod z podpisami; osie z przecinkiem dziesiętnym."""
    for family in SWEEPS:
        line = table[table["family"] == family]
        ax.plot(line[WR], line[AGREE], color=COLORS[family], lw=1.2, alpha=0.45, zorder=1)
    for method, r in table.iterrows():
        ax.scatter(r[WR], r[AGREE], s=75, color=COLORS[r["family"]],
                   marker=MARKERS[r["family"]], edgecolor="white", linewidth=0.8, zorder=3)
        text, offset = LABELS[method]
        ax.annotate(text, (r[WR], r[AGREE]), xytext=offset, textcoords="offset points",
                    ha="left" if offset[0] > 0 else "right", va="center", fontsize=10)
    comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(comma)
    ax.yaxis.set_major_formatter(comma)
    ax.set_xlabel("Średni odsetek zaoszczędzonych drzew WR [%]")
    ax.set_ylabel("Średnia zgodność z pełnym lasem [%]")
    ax.grid(color="0.92", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig: plt.Figure, name: str) -> None:
    """PDF (wektorowy, do pracy) i PNG (podgląd)."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for suffix in ["pdf", "png"]:
        path = PLOTS_DIR / f"{name}.{suffix}"
        fig.savefig(path, dpi=200)
        print(f"saved {path}")
    plt.close(fig)


def main() -> None:
    table = load()
    has_pi = table["pi"].notna()

    fig, ax = plt.subplots(figsize=(7, 4.6))
    draw(ax, table[has_pi])
    for pi in table.loc[has_pi, "pi"].unique():     # obiecana zgodność
        ax.axhline(100 * pi, color="0.4", ls="--", lw=1)
        ax.annotate(rf"cel $\pi$ = {100 * pi:g}%", (0.01, 100 * pi), va="bottom", fontsize=9,
                    xycoords=("axes fraction", "data"), xytext=(0, 3),
                    textcoords="offset points", color="0.3")
    ax.margins(x=0.12, y=0.08)
    save(fig, "binary_tradeoff_pi")

    fig, ax = plt.subplots(figsize=(7, 4.6))
    draw(ax, table[~has_pi])
    ax.margins(x=0.08, y=0.08)
    ax.set_xlim(left=-2)
    save(fig, "binary_tradeoff_no_pi")


if __name__ == "__main__":
    main()
