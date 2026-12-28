# %% [markdown]
# # Przegląd wyników analizy binarnej (analysis2), 13 wybranych wariantów
#
# Czyta pliki CSV z data/results/analysis2/binary/ (najpierw
# `python -m analysis2.binary_analysis`) i pokazuje tabele oraz wykresy; nic nie zapisuje.
# Uruchomienie: komórkami (# %%) w VS Code z katalogu głównego repozytorium albo całość:
# `python -m analysis2.binary_analysis.view`.
#
# **Pytanie badawcze:** ile ewaluacji drzew lasu losowego można zaoszczędzić, zatrzymując
# głosowanie wcześniej, ile kosztuje to w zgodności z pełnym lasem i w trafności, i o ile
# szybsza jest wtedy predykcja? Porównujemy 13 wariantów przy pi = 0,98, z kolejnością drzew
# stałą (bez „shuffled” i „random”) i kalibracją out-of-bag; każdy wariant to osobna metoda.
#
# ## Analizowane warianty
#
# | Wariant | Rodzina | Co go wyróżnia |
# |---|---|---|
# | `IB_pi98` | IB | IB pruning bez zmian |
# | `HYPER_pi98` | HYPER | rozkład a priori z głosów out-of-bag, bez ważenia klas |
# | `HYPER_pi98_bal` | HYPER | jw., z `prior_balance = "balanced"` (klasy ważone po równo) |
# | `OWN_lam0.25_pi98` | OWN | mieszanka HYPER i IB z lambda = 0,25, bez reguły GLEE |
# | `OWN_lam0.5_pi98` | OWN | jw., lambda = 0,5; **odniesienie testów par** |
# | `OWN_lam0.75_pi98` | OWN | jw., lambda = 0,75 |
# | `GLEE_pi98` | GLEE | kolejność stała, `min_votes` = 15 (domyślne przy pi = 0,98) |
# | `MARGIN_k-1` … `MARGIN_k2` | MARGIN | stała liczba drzew z marginesu, k = −1, 0, 1, 2 |
# | `MARGINWC_k2_norm` | MARGIN_WC | margines pesymistyczny, reguła normalna, k = 2 |
# | `SOFTMAX_pi98` | SOFTMAX | softmax głosów z temperaturą kalibrowaną out-of-bag |
# | `full_voting` | — | pełny las (głosowanie twarde), odniesienie |
#
# ## Słownik
#
# **Wielkości i jednostki**
# - **WR** (*work reduction*, redukcja pracy): odsetek zaoszczędzonych ewaluacji drzew,
#   1 − (średnia liczba odpytanych drzew / T). Większa = taniej. W procentach [%].
# - **T**: liczba drzew w lesie (501).
# - **Acc** (*accuracy*, trafność): odsetek poprawnie sklasyfikowanych próbek testowych.
# - **ΔAcc** (*delta accuracy*): trafność metody − trafność pełnego lasu na tych samych
#   próbkach. Ujemna = metoda gorsza od pełnego lasu. W punktach procentowych [pp].
# - **pp**: punkty procentowe (różnica dwóch wartości wyrażonych w procentach).
# - **Dis** (*disagreement*, niezgodność): odsetek próbek, na których metoda daje inną klasę
#   niż pełny las [%]. **Zgodność** (*agreement*) = 1 − Dis.
# - **bal_acc** (*balanced accuracy*, trafność zrównoważona): średnia trafności w obu klasach.
# - **MCC** (*Matthews correlation coefficient*): współczynnik korelacji Matthewsa, miara
#   jakości odporna na niezrównoważenie klas (od −1 do 1).
# - **pi**: wymagany poziom zgodności z pełnym lasem, ustawiany w metodzie (tu 0,98).
# - **przyspieszenie [×]**: czas predykcji pełnego lasu / czas metody na tym samym lesie;
#   2× = dwa razy szybciej, 1× = tak samo jak pełny las.
# - **n**: liczba próbek zbioru, **p** w tabeli zbiorów: liczba cech.
#
# **Organizacja danych**
# - **seed** (ziarno losowania): numer powtórzenia podziału danych (1–5).
# - **fold**: jedna z 5 części walidacji krzyżowej; **przebieg** = (seed, fold), 25 na zbiór.
# - **class_weight**: wagi klas przy uczeniu lasu; „none” = las domyślny, „balanced” = drugi
#   las dla zbiorów niezrównoważonych (imbalanced, rare_event).
# - **model**, **bag_max_features**: „rf” / „none” = las losowy; inne wartości to bagging
#   regresji logistycznej, liniowego SVM i sieci MLP (configs/agreement/binary/bagging.toml
#   i mlp.toml, ten sam plik zgodności, mf 0.7).
# - **komórka**: (zbiór danych, wariant lasu: class_weight, model, bag_max_features): 21 dla
#   lasu losowego i 3 na zbiór (57) po przeliczeniu baggingu.
# - **metoda**: jeden z 13 wariantów z tabeli wyżej, jednostka każdego porównania;
#   **rodzina** (IB, HYPER, …) służy tylko do kolorów na wykresach.
# - **las domyślny**: las bez wag klas; tylko on wchodzi do testów między zbiorami.
# - Prefiksy plików: **00_** = krok 0 (kontrole), **T1–T3**, **T6** = tabele, **S4** = krok 4.
#
# **Statystyka**
# - **przedział ufności 95%**: kolumny `_lo` / `_hi` (dolna / górna granica).
# - **test t Nadeau–Bengio**: test t-Studenta z poprawioną wariancją, bo zbiory uczące
#   przebiegów walidacji krzyżowej się nakładają; dla ΔAcc, trafności i zgodności.
# - **BCa** (*bias-corrected and accelerated bootstrap*): przedział z bootstrapu z poprawką
#   na obciążenie i skośność; dla WR i Dis.
# - **test Friedmana**: test rangowy, czy metody różnią się na wielu zbiorach; **chi²** to
#   jego statystyka (chi-kwadrat), **p** to p-wartość.
# - **test Nemenyiego** i **CD** (*critical difference*, różnica krytyczna): minimalna
#   różnica średnich rang, przy której dwie metody różnią się istotnie.
# - **test Wilcoxona**: test znakowanych rang dla par wyników na tych samych zbiorach.
# - **korekta Holma**: poprawka p-wartości przy wielu porównaniach naraz.
# - **W/T/L** (*win / tie / loss*): wygrane / remisy / porażki `OWN_lam0.5_pi98` na zbiorach.
# - **IQR** (*interquartile range*, rozstęp międzykwartylowy): Q3 − Q1, gdzie Q1 i Q3 to
#   kwartyle; połowa lasów ma wartość między Q1 a Q3.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis2.binary_analysis.data import FAMILY_ORDER, FULL, METHODS, PROPOSED
from analysis2.common.data import CELL, SKLEARN, is_default_forest, variant_suffix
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
SHOWN = [*METHODS, FULL]                            # metody w tabelach, kolejność kolumn


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name, encoding="utf-8-sig")


def title(text: str) -> None:
    print(f"\n=== {text} ===")


# kolor = rodzina (stała kolejność tab10), znacznik = wariant w obrębie rodziny
FAMILY_COLOR = dict(zip(FAMILY_ORDER, plt.get_cmap("tab10").colors))
FAMILY_OF = read("T2_main.csv").drop_duplicates("method").set_index("method")["family"]
COLORS, MARKERS = {FULL: "0.5", SKLEARN: "0.15"}, {FULL: "X", SKLEARN: "*"}
for family, group in FAMILY_OF.loc[METHODS].groupby(FAMILY_OF.loc[METHODS], sort=False):
    for method, marker in zip(group.index, ["o", "s", "^", "v"]):
        COLORS[method], MARKERS[method] = FAMILY_COLOR[family], marker


def legend_handles(methods: list[str]) -> list:
    return [plt.Line2D([], [], color=COLORS[m], marker=MARKERS[m], ls="", label=m)
            for m in methods]


# %% [markdown]
# ## Krok 0 i T1: co analizujemy
#
# **Co badamy:** czy dane są kompletne i poprawne, zanim cokolwiek porównamy: czy każda
# metoda ma wszystkie 25 przebiegów na każdej komórce i czy surowe wyniki są spójne (np.
# metoda, która odpytała wszystkie drzewa, musi dać ten sam wynik co pełny las). Tabela T1
# opisuje zbiory danych: rozmiar, niezrównoważenie klas i jak trudne są dla pełnego lasu.

# %%
for name in ["00_totals.csv", "00_sanity.csv", "T1_datasets.csv"]:
    title(name)
    display(read(name))
counts = read("00_counts.csv")
title(f"missing runs: {counts['missing'].sum()}")

# %% [markdown]
# ## T2: wynik główny
#
# **Co badamy:** ile drzew oszczędza każda metoda (WR) i ile traci w trafności (ΔAcc)
# i zgodności z pełnym lasem (Dis). Wartość = średnia z 25 przebiegów komórki.

# %%
t2 = read("T2_main.csv")
for metric in ["wr_mean [%]", "d_acc_mean [pp]", "dis_mean [%]"]:
    title(f"T2: {metric}")
    table = t2.pivot(index=["type", *CELL], columns="method", values=metric)
    display(table[SHOWN])

# %% [markdown]
# ## T3: testy
#
# **Co badamy:** czy różnice z T2 są statystycznie istotne, czy mogą być przypadkiem.
# - Friedman: czy w ogóle któraś metoda różni się od innych (WR, ΔAcc, Dis), osobno dla
#   zbiorów syntetycznych, rzeczywistych i wszystkich.
# - Wilcoxon: czy `OWN_lam0.5_pi98` jest istotnie lepsza / gorsza od każdej innej metody po
#   zbiorach (jednostka = zbiór, korekta Holma).
# - W/T/L: na ilu zbiorach `OWN_lam0.5_pi98` wygrywa, remisuje lub przegrywa (test t
#   Nadeau–Bengio na 25 przebiegach jednego zbioru; remis = przedział ufności różnicy
#   zawiera 0).

# %%
title("Friedman (default forest)")
display(read("T3_friedman.csv"))
title(f"Wilcoxon {PROPOSED} vs method over datasets (Holm per subset and metric)")
display(read("T3_wilcoxon.csv"))
title(f"win / tie / loss of {PROPOSED} per dataset (Nadeau-Bengio CI of the difference)")
display(read("T3_wtl.csv").pivot(index=["subset", "other"], columns="metric",
                                  values=["win", "tie", "loss"]))


# %% [markdown]
# ## Diagramy różnicy krytycznej (CD)
#
# **Co badamy:** ranking metod po zbiorach. Średnia ranga (1 = najlepsza) mówi, która
# metoda jest zwykle najlepsza; jeśli dwie metody dzieli mniej niż CD (szary pasek sięga
# drugiej), test Nemenyiego ich nie rozróżnia.

# %%
def cd_diagram(ranks: pd.Series, cd: float, label: str) -> None:
    """Średnie rangi (1 = najlepsza) i odcinek CD: metody bliższe niż CD nie różnią się
    istotnie w teście Nemenyiego."""
    ranks = ranks.sort_values()
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(ranks) + 1))
    y = np.arange(len(ranks))[::-1]
    for method, rank, yy in zip(ranks.index, ranks, y):
        ax.scatter(rank, yy, color=COLORS[method], marker=MARKERS[method], s=50, zorder=3)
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
# ## S4: metody uśrednione po zbiorach, cel pi
#
# **Co badamy:**
# - S4_sensitivity: każda metoda uśredniona po zbiorach (las domyślny) i na ilu zbiorach
#   (odsetek) dotrzymuje zgodności ≥ 0,98 oraz straty trafności ≤ 0,5 pp.
# - S4_pi_target: czy metody z parametrem pi dotrzymują obietnicy: czy zgodność z pełnym
#   lasem jest co najmniej pi (MARGIN_k* i MARGINWC_k2_norm nie mają pi, więc ich tu nie ma).

# %%
for name in ["S4_sensitivity.csv", "S4_pi_target.csv"]:
    title(name)
    display(read(name))

# %% [markdown]
# ## Kompromis: WR a ΔAcc każdej metody, zakres WR 95–100%
#
# **Co badamy:** jak wygląda kompromis „oszczędność drzew a strata trafności” dla każdej
# metody na każdym zbiorze. Pokazujemy tylko metody z WR od 95% do 100%: tam są najlepsze
# metody i tam ich różnice są małe, więc w pełnym zakresie osi zlewają się w jeden punkt.
# Metody z WR < 95% (zwykle MARGIN z większym k) są pominięte; ich liczba jest w tytule panelu.
#
# Punkt = metoda (średnia z 25 przebiegów); kolor = rodzina, znacznik = wariant. Najlepsze
# metody leżą w prawym górnym rogu. Linia ciągła = ΔAcc 0 (trafność pełnego lasu),
# przerywana = −0,5 pp.

# %%
WR_MIN = 95.0                                       # dolna granica osi WR [%]
c = t2[t2["method"] != FULL]
for kind in ["synthetic", "real"]:
    cells = c.loc[c["type"] == kind, CELL].drop_duplicates()
    rows = int(np.ceil(len(cells) / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(17, 3.6 * rows), squeeze=False)
    for ax, (_, cell) in zip(axes.flat, cells.iterrows()):
        here = c[(c[CELL] == cell[CELL]).all(axis=1)]
        shown = here[here["wr_mean [%]"] >= WR_MIN]
        for _, r in shown.iterrows():
            ax.scatter(r["wr_mean [%]"], r["d_acc_mean [pp]"], s=40, color=COLORS[r["method"]],
                       marker=MARKERS[r["method"]], alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.axhline(0, color="0.3", lw=0.8)
        ax.axhline(-0.5, color="0.6", ls="--", lw=0.8)
        ax.set_xlim(WR_MIN, 100)
        ax.set_title(f"{cell['dataset']}{variant_suffix(cell)}: {len(shown)} methods, "
                     f"{len(here) - len(shown)} below {WR_MIN:g}%", fontsize=9)
        ax.set_xlabel("WR [%]", fontsize=8)
        ax.set_ylabel("ΔAcc [pp]", fontsize=8)
        ax.tick_params(labelsize=7)
        if shown.empty:
            ax.text(0.5, 0.5, f"no method with WR >= {WR_MIN:g}%", transform=ax.transAxes,
                    ha="center", va="center", fontsize=8, color="0.4")
    for ax in axes.flat[len(cells):]:
        ax.axis("off")
    fig.legend(handles=legend_handles(METHODS), loc="upper center", ncol=6, fontsize=8,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"{kind} datasets: methods with WR >= {WR_MIN:g}%", fontsize=10, y=1.05)
    fig.tight_layout()
    plt.show()

# %% [markdown]
# ## Zbiory syntetyczne od najłatwiejszego (accuracy pełnego lasu) do najtrudniejszego
#
# **Co badamy:** kiedy metody działają. Zbiory syntetyczne różnią się kontrolowanymi
# cechami (szum etykiet, niezrównoważenie, nieliniowość, liczba cech), więc widać, czy
# trudniejszy zbiór (niższa trafność pełnego lasu) oznacza mniejszą oszczędność (WR) albo
# większą stratę trafności (ΔAcc).

# %%
t1 = read("T1_datasets.csv").set_index("dataset")
synthetic = t2[(t2["type"] == "synthetic") & is_default_forest(t2)]
order = t1.loc[synthetic["dataset"].unique(), "acc_full [%]"].sort_values(ascending=False).index
fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
for ax, metric, cmap in [(axes[0], "wr_mean [%]", "Blues"), (axes[1], "d_acc_mean [pp]", "RdBu")]:
    table = synthetic.pivot(index="dataset", columns="method", values=metric).loc[order]
    table = table[SHOWN]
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

# %% [markdown]
# ## T6: prędkość predykcji względem pełnego lasu
#
# **Co badamy:** czy oszczędność drzew (WR) przekłada się na krótszy czas predykcji.
# Czasy pochodzą z osobnego pliku celu CZAS (`configs/time/binary/real.toml`): tylko 11
# zbiorów rzeczywistych, 1 seed × 5 foldów = 55 lasów, czas = mediana z 5 uruchomień,
# jedna sesja. Na każdym lesie przyspieszenie = czas `full_voting` (głosowanie twarde) / czas
# metody; potem średnia, mediana i IQR po 55 lasach. Scenariusz **batch**: cały zbiór testowy
# jednym wywołaniem; **online**: 500 pierwszych próbek po jednej. `rf_sklearn` (rf.predict,
# głosowanie miękkie) jest drugim odniesieniem.
#
# Średnia może być dużo większa od mediany, gdy na kilku zbiorach metoda zatrzymuje się
# bardzo wcześnie; IQR pokazuje typowy rozrzut. Na wykresie: odcinek = IQR (Q1–Q3),
# pionowa kreska = mediana, romb = średnia; oś logarytmiczna, linia przerywana = 1×.

# %%
speed_file = OUT / "T6_speed.csv"
if not speed_file.exists():
    print("no T6_speed.csv: timing file missing when the analysis ran (configs/time/binary/real.toml)")
else:
    speed = read("T6_speed.csv")
    for mode in ["batch", "online"]:
        title(f"T6: speedup vs full_voting, {mode}")
        display(speed[speed["mode"] == mode].drop(columns="mode").set_index("method"))

    order = [*METHODS, FULL, SKLEARN]
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.38 * len(order) + 1.2), sharey=True)
    for ax, mode in zip(axes, ["batch", "online"]):
        s = speed[speed["mode"] == mode].set_index("method").loc[order]
        y = np.arange(len(order))[::-1]
        for method, yy in zip(order, y):
            r, color = s.loc[method], COLORS[method]
            ax.plot([r["speedup_q1"], r["speedup_q3"]], [yy, yy], color=color, lw=6,
                    alpha=0.35, solid_capstyle="round")
            ax.plot([r["speedup_median"]] * 2, [yy - 0.25, yy + 0.25], color=color, lw=2)
            ax.scatter(r["speedup_mean"], yy, marker="D", s=36, color=color,
                       edgecolor="white", linewidth=0.8, zorder=3)
        ax.axvline(1, color="0.5", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_yticks(y, order)
        ax.set_xlabel("speedup vs full_voting [×] (log)")
        ax.set_title(f"{mode}: IQR (bar), median (tick), mean (diamond), 55 forests",
                     fontsize=10)
        ax.grid(axis="x", which="both", color="0.92", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    plt.show()

    per_dataset = read("T6_speed_per_dataset.csv")
    for mode in ["batch", "online"]:
        title(f"T6: mean speedup per dataset (5 folds), {mode}")
        table = per_dataset[per_dataset["mode"] == mode].pivot(
            index="dataset", columns="method", values="speedup_mean")
        display(table[order].round(2))
