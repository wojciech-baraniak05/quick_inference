# %% [markdown]
# # Przegląd wyników analizy binarnej (analysis2)
#
# Czyta pliki CSV z data/results/analysis2/binary/ (najpierw
# `python -m analysis2.binary_analysis`) i pokazuje tabele oraz wykresy; nic nie zapisuje.
# Uruchomienie: komórkami (# %%) w VS Code z katalogu głównego repozytorium albo całość:
# `python -m analysis2.binary_analysis.view`.
#
# **Pytanie badawcze całej analizy:** ile ewaluacji drzew lasu losowego można zaoszczędzić,
# zatrzymując głosowanie wcześniej, i ile kosztuje to w zgodności z pełnym lasem oraz
# w trafności? Która rodzina metod daje najlepszy kompromis i czy metoda własna (OWN) jest
# lepsza od pozostałych?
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
# - **pi**: wymagany poziom zgodności z pełnym lasem, ustawiany w metodzie (np. 0,98).
# - **n**: liczba próbek zbioru, **p** w tabeli zbiorów: liczba cech.
#
# **Organizacja danych**
# - **seed** (ziarno losowania): numer powtórzenia podziału danych (1–5).
# - **fold**: jedna z 5 części walidacji krzyżowej; **przebieg** = (seed, fold), 25 na zbiór.
# - **class_weight**: wagi klas przy uczeniu lasu; „none” = las domyślny, „balanced” = drugi
#   las dla zbiorów niezrównoważonych (imbalanced, rare_event).
# - **komórka**: (zbiór danych, class_weight), razem 21.
# - **wariant**: jedna konfiguracja metody (np. OWN_lam0.5_pi98); **rodzina**: wszystkie
#   warianty jednej metody.
# - **widok A**: wariant rodziny wybrany automatycznie na pozostałych foldach
#   (strojenie leave-one-fold-out, „pomiń jeden fold”); **widok B**: stały budżet;
#   **widok C**: wszystkie warianty bez wyboru.
# - **las domyślny**: las bez wag klas; tylko on wchodzi do testów między zbiorami.
# - Prefiksy plików: **00_** = krok 0 (kontrole), **T1–T5** = tabele 1–5, **S4** = krok 4,
#   **C_** = widok C, **A_** = widok A.
#
# **Rodziny metod wczesnego zatrzymania**
# - **IB** (*instance-based pruning*): stop, gdy prawdopodobieństwo, że lider wygra pełne
#   głosowanie, ≥ pi; płaski rozkład a priori.
# - **HYPER**: jak IB, ale rozkład a priori głosów oszacowany z danych (model urny,
#   rozkład hipergeometryczny).
# - **GLEE** (*Gaussian Lazy Ensemble Evaluation*): gaussowski przedział ufności dla odsetka
#   głosów lidera.
# - **MARGIN**: stała liczba najlepszych drzew wyliczona z marginesu głosowania (parametr k).
# - **MARGIN_PI**: MARGIN z liczbą drzew dobraną pod zgodność pi (wariant własny).
# - **MARGIN_WC** (*worst case*): MARGIN z pesymistycznego marginesu (wariant własny).
# - **OWN**: metoda własna projektu, HYPER zmieszany z IB, opcjonalnie z regułą GLEE.
# - **full_voting**: pełny las (wszystkie T drzew), odniesienie każdego porównania.
#
# **Statystyka**
# - **przedział ufności 95%**: kolumny `_lo` / `_hi` (dolna / górna granica).
# - **test t Nadeau–Bengio**: test t-Studenta z poprawioną wariancją, bo zbiory uczące
#   przebiegów walidacji krzyżowej się nakładają; dla ΔAcc, trafności i zgodności.
# - **BCa** (*bias-corrected and accelerated bootstrap*): przedział z bootstrapu z poprawką
#   na obciążenie i skośność; dla WR i Dis.
# - **test Friedmana**: test rangowy, czy rodziny różnią się na wielu zbiorach; **chi²** to
#   jego statystyka (chi-kwadrat), **p** to p-wartość.
# - **test Nemenyiego** i **CD** (*critical difference*, różnica krytyczna): minimalna
#   różnica średnich rang, przy której dwie rodziny różnią się istotnie.
# - **test Wilcoxona**: test znakowanych rang dla par wyników na tych samych zbiorach.
# - **korekta Holma**: poprawka p-wartości przy wielu porównaniach naraz.
# - **W/T/L** (*win / tie / loss*): wygrane / remisy / porażki OWN na zbiorach.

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
MARKERS = dict(zip([*FAMILY_ORDER, FULL], ["o", "s", "^", "v", "D", "P", "*", "X"]))


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(OUT / name, encoding="utf-8-sig")


def title(text: str) -> None:
    print(f"\n=== {text} ===")


# %% [markdown]
# ## Krok 0 i T1: co analizujemy
#
# **Co badamy:** czy dane są kompletne i poprawne, zanim cokolwiek porównamy: czy każda
# konfiguracja ma wszystkie 25 przebiegów i czy surowe wyniki są spójne (np. metoda, która
# odpytała wszystkie drzewa, musi dać ten sam wynik co pełny las). Tabela T1 opisuje zbiory
# danych: rozmiar, niezrównoważenie klas i jak trudne są dla pełnego lasu.

# %%
for name in ["00_totals.csv", "00_sanity.csv", "T1_datasets.csv"]:
    title(name)
    display(read(name))
counts = read("00_counts.csv")
title(f"missing runs: {counts['missing'].sum()}")

# %% [markdown]
# ## T2: wynik główny (widok A: wariant wybrany na pozostałych foldach)
#
# **Co badamy:** ile drzew oszczędza każda rodzina i ile traci, gdy użytkownik wybiera jej
# wariant uczciwie, bez zaglądania w dane testowe. Dla foldu f wariant wybiera się na
# pozostałych 4 foldach tego samego seeda: największa WR przy zgodności ≥ 0,98. Wynik
# (WR, ΔAcc, Dis) mierzy się na foldzie f; w tabeli średnia z 25 przebiegów.

# %%
t2 = read("T2_main.csv")
for metric in ["wr_mean [%]", "d_acc_mean [pp]", "dis_mean [%]"]:
    title(f"T2: {metric}")
    table = t2.pivot(index=["type", "dataset", "class_weight"], columns="family", values=metric)
    display(table[[*FAMILY_ORDER, FULL]])

# %% [markdown]
# ## T3: testy
#
# **Co badamy:** czy różnice z T2 są statystycznie istotne, czy mogą być przypadkiem.
# - Friedman: czy w ogóle któraś rodzina różni się od innych (WR, ΔAcc, Dis), osobno dla
#   zbiorów syntetycznych, rzeczywistych i wszystkich.
# - Wilcoxon: czy OWN jest istotnie lepsza / gorsza od każdej innej rodziny po zbiorach
#   (jednostka = zbiór, korekta Holma).
# - W/T/L: na ilu zbiorach OWN wygrywa, remisuje lub przegrywa (test t Nadeau–Bengio na 25
#   przebiegach jednego zbioru; remis = przedział ufności różnicy zawiera 0).

# %%
title("Friedman (default forest)")
display(read("T3_friedman.csv"))
title("Wilcoxon OWN vs family over datasets (Holm per subset and metric)")
display(read("T3_wilcoxon.csv"))
title("win / tie / loss of OWN per dataset (Nadeau-Bengio CI of the difference)")
display(read("T3_wtl.csv").pivot(index=["subset", "other"], columns="metric",
                                  values=["win", "tie", "loss"]))


# %% [markdown]
# ## Diagramy różnicy krytycznej (CD)
#
# **Co badamy:** ranking rodzin po zbiorach. Średnia ranga (1 = najlepsza) mówi, która
# rodzina jest zwykle najlepsza; jeśli dwie rodziny dzieli mniej niż CD (szary pasek sięga
# drugiej), test Nemenyiego ich nie rozróżnia.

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
#
# **Co badamy:**
# - T4: porównanie przy tym samym „budżecie”: ile drzew rodzina oszczędza, jeśli wolno
#   stracić najwyżej 0,5 / 1 pp trafności albo trzeba zachować zgodność ≥ 0,98 / 0,99,
#   i ile traci, jeśli chce oszczędzić co najmniej 50% / 75% drzew.
# - T5: który wariant każdej rodziny warto przyjąć jako domyślny (najczęściej wybierany
#   w strojeniu) i na których zbiorach zawodzi.
# - S4_pi_target: czy metody dotrzymują obietnicy: czy zgodność z pełnym lasem jest
#   co najmniej pi, które ustawiono w metodzie.
# - S4_sensitivity: jak wynik zależy od parametrów; czy rodzina działa dobrze dla wielu
#   wartości parametru, czy tylko dla jednej.

# %%
for name in ["T4_fixed_budget.csv", "T5_defaults.csv", "S4_pi_target.csv",
             "S4_sensitivity.csv"]:
    title(name)
    display(read(name))

# %% [markdown]
# ## Kompromis: WR a ΔAcc każdego wariantu (widok C), zakres WR 95–100%
#
# **Co badamy:** jak wygląda kompromis „oszczędność drzew a strata trafności” dla każdego
# wariantu na każdym zbiorze, bez automatycznego wyboru. Pokazujemy tylko warianty
# z WR od 95% do 100%: tam są najlepsze metody i tam ich różnice są małe, więc w pełnym
# zakresie osi zlewają się w jeden punkt. Warianty z WR < 95% są pominięte (liczba
# pominiętych w tytule panelu; pełny las, WR = 0, też jest poza zakresem).
#
# Punkt = wariant (średnia z 25 przebiegów); kolor i znacznik = rodzina; większy punkt
# z czarną obwódką = wariant domyślny rodziny. Najlepsze warianty leżą w prawym górnym rogu.
# Linia ciągła = ΔAcc 0 (trafność pełnego lasu), przerywana = −0,5 pp.

# %%
WR_MIN = 95.0                                       # dolna granica osi WR [%]
c = read("C_configs.csv")
for kind in ["synthetic", "real"]:
    cells = c.loc[c["type"] == kind, ["dataset", "class_weight"]].drop_duplicates()
    rows = int(np.ceil(len(cells) / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(17, 3.6 * rows), squeeze=False)
    for ax, (_, cell) in zip(axes.flat, cells.iterrows()):
        here = c[(c["dataset"] == cell["dataset"]) & (c["class_weight"] == cell["class_weight"])]
        shown = here[here["wr_mean [%]"] >= WR_MIN]
        for family in FAMILY_ORDER:
            p = shown[shown["family"] == family]
            ax.scatter(p["wr_mean [%]"], p["d_acc_mean [pp]"], s=30, color=COLORS[family],
                       marker=MARKERS[family], alpha=0.8, label=family)
            default = p[p["is_default"]]
            ax.scatter(default["wr_mean [%]"], default["d_acc_mean [pp]"], s=90,
                       color=COLORS[family], marker=MARKERS[family], edgecolor="black",
                       linewidth=1.2, zorder=3)
        ax.axhline(0, color="0.3", lw=0.8)
        ax.axhline(-0.5, color="0.6", ls="--", lw=0.8)
        ax.set_xlim(WR_MIN, 100)
        suffix = "" if cell["class_weight"] == "none" else f" ({cell['class_weight']})"
        ax.set_title(f"{cell['dataset']}{suffix}: {len(shown)} variants, "
                     f"{len(here) - len(shown)} below {WR_MIN:g}%", fontsize=9)
        ax.set_xlabel("WR [%]", fontsize=8)
        ax.set_ylabel("ΔAcc [pp]", fontsize=8)
        ax.tick_params(labelsize=7)
        if shown.empty:
            ax.text(0.5, 0.5, f"no variant with WR >= {WR_MIN:g}%", transform=ax.transAxes,
                    ha="center", va="center", fontsize=8, color="0.4")
    for ax in axes.flat[len(cells):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color=COLORS[f], marker=MARKERS[f], ls="", label=f)
               for f in FAMILY_ORDER]
    fig.legend(handles=handles, loc="upper center", ncol=len(FAMILY_ORDER), fontsize=8,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"{kind} datasets: variants with WR >= {WR_MIN:g}% "
                 f"(black outline = family default)", fontsize=10, y=1.03)
    fig.tight_layout()
    plt.show()

# %% [markdown]
# ## Zbiory syntetyczne od najłatwiejszego (accuracy pełnego lasu) do najtrudniejszego
#
# **Co badamy:** kiedy metody działają. Zbiory syntetyczne różnią się kontrolowanymi
# cechami (szum etykiet, niezrównoważenie, nieliniowość, liczba cech), więc widać, czy
# trudniejszy zbiór (niższa trafność pełnego lasu) oznacza mniejszą oszczędność (WR) albo
# większą stratę trafności (ΔAcc). Wartości z widoku A (po strojeniu).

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
