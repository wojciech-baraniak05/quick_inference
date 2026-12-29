"""Wykres kompromisu: oszczędność drzew (WR) a zgodność z pełnym lasem, osobno dla metod
dobierających liczbę drzew do próbki (IB, HYPER, MIX, GLEE, SOFTMAX) i dla rodziny MARGIN
(stała liczba drzew dla wszystkich próbek).

    python -m analysis2.binary_analysis            # najpierw analiza (liczniki w cache/)
    python -m analysis2.binary_analysis.tradeoff   # -> data/plots/binary_tradeoff_*.{pdf,png}

Punkt = metoda: średnia po przebiegach zbioru, potem po zbiorach (las domyślny), czyli jak
w S4_sensitivity.csv. Liczby pochodzą z liczników wszystkich metod pliku wyników, więc na
wykresie mogą być warianty spoza data.METHODS (nie wchodzą one do tabel ani testów).
Napisy na wykresach są po polsku, bo trafiają do pracy. Metoda OWN nazywa się w pracy MIX;
w kodzie i plikach wyników zostaje OWN."""
import matplotlib

matplotlib.use("Agg")                               # tylko zapis do plików, bez okna

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter

from analysis2.binary_analysis.data import FAMILIES, FAMILY_ORDER
from analysis2.common.data import is_default_forest
from benchmark.paths import PLOTS_DIR, RESULTS_DIR

SOURCE = RESULTS_DIR / "analysis2" / "binary" / "cache" / "counts.parquet"
# metody wykresu -> (podpis, przesunięcie podpisu od punktu w pt)
Labels = dict[str, tuple[str, tuple[int, int]]]
ADAPTIVE: Labels = {
    "IB_pi98": ("IB", (-9, 3)),
    "HYPER_pi98": ("HYPER", (9, 0)),
    "HYPER_pi98_bal": ("HYPER bal.", (-9, 0)),
    "OWN_lam0.25_pi98": (r"MIX $\lambda$ = 0,25", (9, 3)),
    "OWN_lam0.5_pi98": (r"MIX $\lambda$ = 0,5", (9, 1)),
    "OWN_lam0.75_pi98": (r"MIX $\lambda$ = 0,75", (9, 0)),
    "OWN_lam0.9_pi98": (r"MIX $\lambda$ = 0,9", (9, 0)),
    "GLEE_pi98": ("GLEE", (9, 0)),
    "SOFTMAX_pi98": ("SOFTMAX", (-9, 0)),
}
MARGIN: Labels = {
    "MARGIN_k-1": (r"MARGIN $k$ = −1", (-9, -5)),
    "MARGIN_k0": (r"MARGIN $k$ = 0", (9, 2)),
    "MARGIN_k0_norank": (r"MARGIN $k$ = 0", (9, 0)),
    "MARGIN_k1": (r"$k$ = 1", (9, 3)),
    "MARGIN_k2": (r"$k$ = 2", (9, 3)),
    "MARGINPI_pi98": (r"MARGIN PI $\pi$ = 0,98", (9, 0)),
    "MARGINPI_pi98_norank": (r"MARGIN PI $\pi$ = 0,98", (9, 0)),
    "MARGINWC_pi98": (r"MARGIN WC $\pi$ = 0,98", (9, 0)),
    "MARGINWC_pi98_norank": (r"MARGIN WC $\pi$ = 0,98", (9, 0)),
    "MARGINWC_k2_norm": (r"MARGIN WC $k$ = 2", (9, 3)),
    "MARGINWC_k1_norm": (r"MARGIN WC $k$ = 1", (-9, -6)),
    "MARGINWC_k0_norm": (r"MARGIN WC $k$ = 0", (-9, -9)),
    "MARGINWC_k-1_norm": (r"MARGIN WC $k$ = −1", (-9, 0)),
}
TARGET = 98                                         # obiecana zgodność metod z pi [%]
# kolor i znacznik = rodzina (kolory jak w view.py)
COLORS = dict(zip(FAMILY_ORDER, plt.get_cmap("tab10").colors))
MARKERS = dict(zip(FAMILY_ORDER, "osD^PvXp"))
# warianty różniące się jednym parametrem (lambda, k), połączone linią
SWEEPS = [["OWN_lam0.25_pi98", "OWN_lam0.5_pi98", "OWN_lam0.75_pi98", "OWN_lam0.9_pi98"],
          ["MARGIN_k-1", "MARGIN_k0", "MARGIN_k1", "MARGIN_k2"],
          ["MARGINWC_k-1_norm", "MARGINWC_k0_norm", "MARGINWC_k1_norm", "MARGINWC_k2_norm"]]


def load() -> pd.DataFrame:
    """Wiersz na metodę wykresów: family, wr, agree [%]. Brak pliku albo metody = błąd."""
    if not SOURCE.exists():
        raise SystemExit(f"{SOURCE} not found: run python -m analysis2.binary_analysis first")
    c = pd.read_parquet(SOURCE)
    methods = [*ADAPTIVE, *MARGIN]
    c = c[c["method"].isin(methods) & (c["train_set"] == "train") & is_default_forest(c)]
    if missing := set(methods) - set(c["method"]):
        raise SystemExit(f"methods missing from the results file: {sorted(missing)}")
    c = c.assign(family=c["method_type"].astype(str).map(FAMILIES),
                 wr=100 * (1 - c["trees_sum"] / (c["T"] * c["n"])),
                 agree=100 * c["n_agree"] / c["n"])
    per_dataset = c.groupby(["method", "family", "dataset"], observed=True)[["wr", "agree"]].mean()
    return per_dataset.groupby(["method", "family"], observed=True).mean().reset_index("family")


def draw(table: pd.DataFrame, labels: Labels, height: float = 4.6) -> tuple[plt.Figure, Axes]:
    """Punkty metod z podpisami i linia obiecanej zgodności; pusty znacznik = bez rankingu."""
    fig, ax = plt.subplots(figsize=(7, height))
    for sweep in SWEEPS:
        if set(sweep) <= set(labels):
            line = table.loc[sweep]
            ax.plot(line["wr"], line["agree"], color=COLORS[line["family"].iloc[0]], lw=1.2,
                    alpha=0.45, zorder=1)
    for method, (text, offset) in labels.items():
        family, wr, agree = table.loc[method, ["family", "wr", "agree"]]
        color, hollow = COLORS[family], method.endswith("_norank")
        ax.scatter(wr, agree, s=60 if hollow else 75, marker=MARKERS[family],
                   facecolor="white" if hollow else color,
                   edgecolor=color if hollow else "white",
                   linewidth=1.6 if hollow else 0.8, zorder=3)
        ax.annotate(text, (wr, agree), xytext=offset, textcoords="offset points",
                    ha="left" if offset[0] > 0 else "right", va="center", fontsize=9.5)
    ax.axhline(TARGET, color="0.4", ls="--", lw=1)
    ax.annotate(rf"cel $\pi$ = {TARGET}%", (0.01, TARGET), va="bottom", fontsize=9,
                xycoords=("axes fraction", "data"), xytext=(0, 3),
                textcoords="offset points", color="0.3")
    comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(comma)
    ax.yaxis.set_major_formatter(comma)
    ax.set_xlabel("Średni odsetek zaoszczędzonych drzew WR [%]")
    ax.set_ylabel("Średnia zgodność z pełnym lasem [%]")
    ax.grid(color="0.92", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=0.12, y=0.08)
    return fig, ax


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
    print(table.loc[[*ADAPTIVE, *MARGIN]].round(2).to_string())

    fig, _ = draw(table, ADAPTIVE)
    save(fig, "binary_tradeoff_pi")

    fig, ax = draw(table, MARGIN, height=6.5)
    ax.set_xlim(-2, 103)                            # miejsce na podpisy po prawej
    style = dict(color="0.35", marker="o", ls="", markersize=7)
    ax.legend(handles=[plt.Line2D([], [], **style, label="z rankingiem drzew"),
                       plt.Line2D([], [], **style, markerfacecolor="white", markeredgewidth=1.6,
                                  label="bez rankingu (norank)")],
              loc="upper right", frameon=False, fontsize=9)
    save(fig, "binary_tradeoff_margin")


if __name__ == "__main__":
    main()
