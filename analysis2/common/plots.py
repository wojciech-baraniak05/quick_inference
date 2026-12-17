"""Wspólna część notatników view.py analizy wieloklasowej i regresji: odczyt CSV i wykresy.
Nic nie zapisuje. Kolor = rodzina metod, znacznik = wariant w obrębie rodziny."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis2.common.data import SKLEARN, Setup
from benchmark.paths import RESULTS_DIR

try:
    from IPython.display import display
except ImportError:                                 # poza notatnikiem: zwykły wydruk
    def display(table: pd.DataFrame) -> None:
        print(table.to_string())

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_rows", 200)


def title(text: str) -> None:
    print(f"\n=== {text} ===")


class Results:
    """Pliki CSV jednej analizy (data/results/analysis2/<name>/) ze stylem jej metod."""

    def __init__(self, name: str, setup: Setup) -> None:
        self.dir, self.setup = RESULTS_DIR / "analysis2" / name, setup
        self.shown = [*setup.methods, setup.full]
        family = (self.read("T2_main.csv").drop_duplicates("method")
                  .set_index("method")["family"].loc[setup.methods])
        self.colors = {setup.full: "0.5", SKLEARN: "0.15"}
        self.markers = {setup.full: "X", SKLEARN: "*"}
        for color, (_, group) in zip(plt.get_cmap("tab10").colors,
                                     family.groupby(family, sort=False)):
            for method, marker in zip(group.index, "os^vDPp<>h"):
                self.colors[method], self.markers[method] = color, marker

    def read(self, file: str) -> pd.DataFrame:
        return pd.read_csv(self.dir / file, encoding="utf-8-sig")

    def exists(self, file: str) -> bool:
        return Path(self.dir / file).exists()

    # --------------------------------------------------------------------------------------
    # tabele
    # --------------------------------------------------------------------------------------
    def show(self, *files: str) -> None:
        for file in files:
            title(file)
            display(self.read(file))

    def show_t2(self, *metrics: str) -> None:
        """T2 jako tabele zbiór x metoda, jedna na metrykę."""
        t2 = self.read("T2_main.csv")
        for metric in metrics:
            title(f"T2: {metric}")
            table = t2.pivot(index=["type", "dataset", "class_weight"], columns="method",
                             values=metric)
            display(table[self.shown])

    def show_tests(self) -> None:
        proposed = self.setup.proposed
        title("Friedman")
        display(self.read("T3_friedman.csv"))
        title(f"Wilcoxon {proposed} vs method over datasets (Holm per subset and metric)")
        display(self.read("T3_wilcoxon.csv"))
        title(f"win / tie / loss of {proposed} per dataset (Nadeau-Bengio CI)")
        display(self.read("T3_wtl.csv").pivot(index=["subset", "other"], columns="metric",
                                              values=["win", "tie", "loss"]))

    # --------------------------------------------------------------------------------------
    # wykresy
    # --------------------------------------------------------------------------------------
    def cd_diagrams(self, subset: str = "all") -> None:
        """Średnie rangi metod (1 = najlepsza), panel na metrykę. Szary pasek ma długość CD:
        metody, do których sięga, nie różnią się istotnie w teście Nemenyiego."""
        ranks = self.read("T3_ranks.csv")
        ranks = ranks[ranks["subset"] == subset]
        metrics = list(self.setup.tests)
        fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics),
                                                           0.4 * len(self.shown) + 1.2))
        for ax, metric in zip(axes, metrics):
            g = ranks[ranks["metric"] == metric].sort_values("mean_rank")
            y = np.arange(len(g))[::-1]
            cd = g["cd"].iloc[0]
            ax.hlines(y, g["mean_rank"], g["mean_rank"] + cd, color="0.85", lw=5, zorder=1)
            for method, rank, yy in zip(g["method"], g["mean_rank"], y):
                ax.scatter(rank, yy, color=self.colors[method], marker=self.markers[method],
                           s=55, zorder=3)
            ax.set_yticks(y, g["method"])
            ax.set_xlabel("mean rank (1 = best)")
            ax.set_title(f"{metric}: {subset} datasets, N = {g['N'].iloc[0]}, CD = {cd:.2f}",
                         fontsize=10)
        fig.tight_layout()
        plt.show()

    def tradeoff(self, y: str, loss: float | None = -0.5) -> None:
        """Oszczędność drzew (WR) a metryka y, panel na zbiór, punkt = metoda. Linia ciągła:
        poziom pełnego lasu, przerywana: loss."""
        t2 = self.read("T2_main.csv")
        t2 = t2[(t2["method"] != self.setup.full) & (t2["class_weight"] == "none")]
        datasets = t2[["type", "dataset"]].drop_duplicates().to_numpy()
        rows = int(np.ceil(len(datasets) / 5))
        fig, axes = plt.subplots(rows, 5, figsize=(18, 3.1 * rows), squeeze=False)
        for ax in axes.flat[len(datasets):]:
            ax.axis("off")
        for ax, (kind, dataset) in zip(axes.flat, datasets):
            for _, r in t2[t2["dataset"] == dataset].iterrows():
                ax.scatter(r["wr_mean [%]"], r[y], s=45, color=self.colors[r["method"]],
                           marker=self.markers[r["method"]], alpha=0.85, edgecolor="white",
                           linewidth=0.5)
            ax.axhline(0, color="0.3", lw=0.8)
            if loss is not None:
                ax.axhline(loss, color="0.6", ls="--", lw=0.8)
            ax.set_xlim(-3, 103)
            ax.set_title(f"{dataset} ({kind})", fontsize=9)
            ax.tick_params(labelsize=7)
        fig.supxlabel("WR [%]", fontsize=10)
        fig.supylabel(y, fontsize=10)
        handles = [plt.Line2D([], [], color=self.colors[m], marker=self.markers[m], ls="",
                              label=m) for m in self.setup.methods]
        fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9,
                   bbox_to_anchor=(0.5, 1.0))
        fig.tight_layout(rect=(0.015, 0.015, 1, 1))
        plt.show()

    def heatmaps(self, order_by: str, quality: str) -> None:
        """WR i różnica jakości na (zbiór, metoda); zbiory od najłatwiejszego dla pełnego lasu
        (kolumna order_by tabeli T1)."""
        t1, t2 = self.read("T1_datasets.csv"), self.read("T2_main.csv")
        order = t1.sort_values(order_by, ascending=False)["dataset"]
        t2 = t2[t2["class_weight"] == "none"]
        methods = self.setup.methods
        fig, axes = plt.subplots(1, 2, figsize=(7 + 1.3 * len(methods), 0.36 * len(order) + 2),
                                 sharey=True)
        for ax, metric, cmap in [(axes[0], "wr_mean [%]", "Blues"), (axes[1], quality, "RdBu")]:
            table = t2.pivot(index="dataset", columns="method", values=metric)
            values = table.loc[order, methods].to_numpy()
            limit = 100 if cmap == "Blues" else max(np.abs(values).max(), 1e-9)
            image = ax.imshow(values, cmap=cmap, aspect="auto", vmax=limit,
                              vmin=0 if cmap == "Blues" else -limit)
            ax.set_xticks(range(len(methods)), methods, rotation=40, ha="right")
            ax.set_yticks(range(len(order)), order)
            for (i, j), v in np.ndenumerate(values):
                ax.text(j, i, f"{v:.1f}" if cmap == "Blues" else f"{v:+.2f}", ha="center",
                        va="center", fontsize=8,
                        color="white" if abs(v) > 0.6 * limit else "black")
            ax.set_title(metric, fontsize=10)
            fig.colorbar(image, ax=ax)
        fig.tight_layout()
        plt.show()

    def speed(self) -> None:
        """T6: tabela i wykres przyspieszenia względem pełnego lasu (batch i online)."""
        if not self.exists("T6_speed.csv"):
            print("no T6_speed.csv: timing file missing when the analysis ran")
            return
        speed, order = self.read("T6_speed.csv"), [*self.shown, SKLEARN]
        fig, axes = plt.subplots(1, 2, figsize=(14, 0.38 * len(order) + 1.2), sharey=True)
        y = np.arange(len(order))[::-1]
        for ax, mode in zip(axes, ["batch", "online"]):
            s = speed[speed["mode"] == mode].set_index("method")
            title(f"T6: speedup vs {self.setup.full}, {mode}")
            display(s.drop(columns="mode"))
            if s.empty:
                continue
            for method, yy in zip(order, y):
                r, color = s.loc[method], self.colors[method]
                ax.plot([r["speedup_q1"], r["speedup_q3"]], [yy, yy], color=color, lw=6,
                        alpha=0.35, solid_capstyle="round")
                ax.plot([r["speedup_median"]] * 2, [yy - 0.25, yy + 0.25], color=color, lw=2)
                ax.scatter(r["speedup_mean"], yy, marker="D", s=36, color=color,
                           edgecolor="white", linewidth=0.8, zorder=3)
            ax.axvline(1, color="0.5", ls="--", lw=0.8)
            ax.set_xscale("log")
            ax.set_yticks(y, order)
            ax.set_xlabel(f"speedup vs {self.setup.full} [×] (log)")
            ax.set_title(f"{mode}: IQR (bar), median (tick), mean (diamond), "
                         f"{int(s['n_forests'].max())} forests", fontsize=10)
            ax.grid(axis="x", which="both", color="0.92", lw=0.6)
            ax.set_axisbelow(True)
        fig.tight_layout()
        plt.show()
