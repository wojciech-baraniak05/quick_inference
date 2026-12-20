# %% [markdown]
# # Przegląd wyników analizy regresji (analysis2)
#
# Czyta pliki CSV z data/results/analysis2/regression/ (najpierw
# `python -m analysis2.regression_analysis`) i pokazuje tabele oraz wykresy; nic nie zapisuje.
# Uruchomienie: komórkami (# %%) w VS Code z katalogu głównego repozytorium albo całość:
# `python -m analysis2.regression_analysis.view`.
#
# Plik wyników: configs/agreement/regression/t51.toml (5 seedów × 5 foldów, lasy po 51 drzew,
# głębokość 5). Czasy (T6) to pojedyncze pomiary z tego samego pliku (`n_repeats = 1`).
#
# ## Słownik
#
# - **WR** (*work reduction*): odsetek zaoszczędzonych ewaluacji drzew [%]; większa = taniej.
# - **R²**: odsetek wyjaśnionej wariancji celu [%]; **ΔR²** = R² metody − R² pełnego lasu [pp].
# - **rmse_rel**: o ile procent RMSE metody jest większe od RMSE pełnego lasu.
# - **delta**: dopuszczalna różnica wyniku metody i pełnego lasu; `ds0.05` w nazwie oznacza
#   delta = 5% odchylenia standardowego celu.
# - **zgodność** (agree): odsetek próbek, których wynik różni się od pełnego lasu najwyżej
#   o delta metody; ma być ≥ **pi**.
# - **dev**: typowa odległość od pełnego lasu (RMSE względem niego) w % odchylenia
#   standardowego celu. Nie zależy od delty, więc porównuje metody o różnych deltach.
# - **toob**: z iloma wynikami drzew równoważna jest początkowa wariancja out-of-bag w OWNREG.

# %%
from analysis2.common.plots import Results
from analysis2.regression_analysis.data import SETUP

results = Results("regression", SETUP)

# %% [markdown]
# ## Krok 0 i T1: co analizujemy
#
# `00_methods`: wszystkie metody pliku i czy wchodzą do analizy. T1: zbiory i jakość pełnego
# lasu; R² bliskie 0 oznacza, że las niczego się na zbiorze nie nauczył.

# %%
results.show("00_methods.csv", "00_totals.csv", "00_sanity.csv", "T1_datasets.csv")

# %% [markdown]
# ## T2: wynik główny
#
# Ile drzew oszczędza metoda, ile traci na jakości i czy trzyma się pełnego lasu.

# %%
results.show_t2("wr_mean [%]", "d_r2_mean [pp]", "agree_mean [%]", "dev_mean [%]")

# %% [markdown]
# ## T3: testy i średnie rangi
#
# Friedman: czy metody w ogóle się różnią. Wilcoxon: metoda własna wobec każdej innej po
# zbiorach. Na diagramach szary pasek ma długość CD: metody, do których sięga, nie różnią się
# istotnie.

# %%
results.show_tests()
results.cd_diagrams()

# %% [markdown]
# ## S4: metody uśrednione po zbiorach, cel pi a zgodność

# %%
results.show("S4_sensitivity.csv", "S4_pi_target.csv")

# %% [markdown]
# ## Kompromis: oszczędność drzew a strata jakości
#
# Najlepsze metody leżą w prawym górnym rogu panelu. Linia ciągła = R² pełnego lasu. Mapa
# ciepła: te same liczby, zbiory od najłatwiejszego.

# %%
results.tradeoff("d_r2_mean [pp]", loss=None)
results.heatmaps(order_by="r2_full [%]", quality="d_r2_mean [pp]")

# %% [markdown]
# ## T6: prędkość predykcji względem pełnego lasu
#
# Odcinek = IQR po lasach, kreska = mediana, romb = średnia. W pliku testowym czas to
# pojedynczy pomiar (`n_repeats = 1`), więc jest tylko orientacyjny.

# %%
results.speed()

# %%
