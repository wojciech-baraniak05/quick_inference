# %% [markdown]
# # Przegląd wyników analizy binarnej (analysis2)
#
# Czyta pliki CSV z data/results/analysis2/binary/ (najpierw
# `python -m analysis2.binary_analysis`) i pokazuje tabele oraz wykresy; nic nie zapisuje.
# Uruchomienie: komórkami (# %%) w VS Code z katalogu głównego repozytorium albo całość:
# `python -m analysis2.binary_analysis.view`.
#
# ΔAcc = accuracy metody - accuracy pełnego lasu [pp], WR = work reduction (odsetek
# zaoszczędzonych ewaluacji drzew) [%], Dis = niezgodność z pełnym lasem [%].
# Przedziały: 95%, Nadeau-Bengio (ΔAcc, accuracy, zgodność) albo BCa (WR, Dis), 25 przebiegów.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis2.binary_analysis.data import FAMILY_ORDER, FULL
from benchmark.paths import RESULTS_DIR

try:
    from IPython.display import display
except ImportError:                                 # poza notatnikiem: zwykły wydruk
    def display(table: pd.DataFrame) -> None:
        print(table.to_string())

OUT = RESULTS_DIR / "analysis2" / "binary"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)
COLORS = dict(zip([*FAMILY_ORDER, FULL], [*plt.get_cmap("tab10").colors[:7], "0.5"]))


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name, encoding="utf-8-sig")


def title(text: str) -> None:
    print(f"\n=== {text} ===")


# %% [markdown]
# ## Krok 0 i T1: co analizujemy

# %%
for name in ["00_totals.csv", "00_sanity.csv", "T1_datasets.csv"]:
    title(name)
    display(read(name))
counts = read("00_counts.csv")
title(f"missing runs: {counts['missing'].sum()}")

# %% [markdown]
# ## T2: wynik główny (widok A: wariant wybrany na pozostałych foldach)

# %%
t2 = read("T2_main.csv")
for metric in ["wr_mean [%]", "d_acc_mean [pp]", "dis_mean [%]"]:
    title(f"T2: {metric}")
    table = t2.pivot(index=["type", "dataset", "class_weight"], columns="family", values=metric)
    display(table[[*FAMILY_ORDER, FULL]])

# %% [markdown]
# ## T3: testy

# %%
title("Friedman (default forest)")
display(read("T3_friedman.csv"))
title("Wilcoxon OWN vs family over datasets (Holm per subset and metric)")
display(read("T3_wilcoxon.csv"))
title("win / tie / loss of OWN per dataset (Nadeau-Bengio CI of the difference)")
display(read("T3_wtl.csv").pivot(index=["subset", "other"], columns="metric",
                                  values=["win", "tie", "loss"]))


# %%
def cd_diagram(ranks: pd.Series, cd: float, label: str) -> None:
    """Średnie rangi (1 = najlepsza) i odcinek CD: metody bliższe niż CD nie różnią się
    istotnie w teście Nemenyiego."""
    ranks = ranks.sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(ranks) + 1))
    y = np.arange(len(ranks))[::-1]
    ax.scatter(ranks, y, color=[COLORS[m] for m in ranks.index], zorder=3)
    ax.set_yticks(y, ranks.index)
    ax.plot([1, 1 + cd], [len(ranks)] * 2, color="black", lw=2)
    ax.text(1 + cd / 2, len(ranks) + 0.2, f"CD = {cd:.2f}", ha="center", fontsize=8)
    for rank, yy in zip(ranks, y):               # zasięg CD od każdej metody
        ax.plot([rank, rank + cd], [yy, yy], color="0.8", lw=4, zorder=1)
    ax.set_xlabel("mean rank (1 = best)")
    ax.set_title(label, fontsize=10)
    fig.tight_layout()
    plt.show()


ranks = read("T3_ranks.csv")
for (subset, metric), g in ranks.groupby(["subset", "metric"], sort=False):
    cd_diagram(g.set_index("method")["mean_rank"], g["cd"].iloc[0],
               f"{metric}, {subset} datasets (N = {g['N'].iloc[0]})")

# %% [markdown]
# ## T4: stały budżet (widok B), T5: zalecane warianty, cel pi

# %%
for name in ["T4_fixed_budget.csv", "T5_defaults.csv", "S4_pi_target.csv",
             "S4_sensitivity.csv"]:
    title(name)
    display(read(name))

# %% [markdown]
# ## Kompromis: WR a ΔAcc każdego wariantu (widok C)
# Punkt = wariant (średnia z 25 przebiegów), gwiazdka = pełny las, linia przerywana = -0.5 pp.

# %%
c = read("C_configs.csv")
for kind in ["synthetic", "real"]:
    cells = c.loc[c["type"] == kind, ["dataset", "class_weight"]].drop_duplicates()
    rows = int(np.ceil(len(cells) / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(16, 3.2 * rows), squeeze=False)
    for ax, (_, cell) in zip(axes.flat, cells.iterrows()):
        here = c[(c["dataset"] == cell["dataset"]) & (c["class_weight"] == cell["class_weight"])]
        for family, p in here.groupby("family"):
            ax.scatter(p["wr_mean [%]"], p["d_acc_mean [pp]"], s=15, color=COLORS[family],
                       label=family)
        ax.scatter([0], [0], marker="*", s=120, color=COLORS[FULL], label=FULL)
        ax.axhline(-0.5, color="0.6", ls="--", lw=0.8)
        suffix = "" if cell["class_weight"] == "none" else f" ({cell['class_weight']})"
        ax.set_title(cell["dataset"] + suffix, fontsize=9)
        ax.set_xlabel("WR [%]", fontsize=8)
        ax.set_ylabel("ΔAcc [pp]", fontsize=8)
    for ax in axes.flat[len(cells):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6)
    fig.suptitle(f"{kind} datasets", fontsize=10)
    fig.tight_layout()
    plt.show()

# %% [markdown]
# ## Zbiory syntetyczne od najłatwiejszego (accuracy pełnego lasu) do najtrudniejszego

# %%
t1 = read("T1_datasets.csv").set_index("dataset")
synthetic = t2[(t2["type"] == "synthetic") & (t2["class_weight"] == "none")]
order = t1.loc[synthetic["dataset"].unique(), "acc_full [%]"].sort_values(ascending=False).index
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, metric, cmap in [(axes[0], "wr_mean [%]", "Blues"), (axes[1], "d_acc_mean [pp]", "RdBu")]:
    table = synthetic.pivot(index="dataset", columns="family", values=metric).loc[order]
    table = table[[*FAMILY_ORDER, FULL]]
    limit = np.abs(table.to_numpy()).max()
    image = ax.imshow(table, cmap=cmap, aspect="auto", vmin=0 if cmap == "Blues" else -limit,
                      vmax=limit)
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=45, ha="right")
    ax.set_yticks(range(table.shape[0]), table.index)
    for (i, j), v in np.ndenumerate(table.to_numpy()):
        ax.text(j, i, f"{v:.1f}" if cmap == "Blues" else f"{v:+.2f}", ha="center",
                va="center", fontsize=7, color="white" if abs(v) > 0.6 * limit else "black")
    fig.colorbar(image, ax=ax, label=metric)
fig.tight_layout()
plt.show()
