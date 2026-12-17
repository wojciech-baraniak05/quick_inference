# %% [markdown]
# # Przegląd wyników analizy wieloklasowej (analysis2)
#
# Czyta pliki CSV z data/results/analysis2/multiclass/ (najpierw
# `python -m analysis2.multiclass_analysis`) i pokazuje tabele oraz wykresy; nic nie zapisuje.
# Uruchomienie: komórkami (# %%) w VS Code z katalogu głównego repozytorium albo całość:
# `python -m analysis2.multiclass_analysis.view`.
#
# **Plik testowy** (1 seed × 2 foldy): liczby pokazują, że wszystko się liczy, ale przedziały
# ufności i testy W/T/L nic jeszcze nie znaczą.
#
# ## Słownik
#
# - **WR** (*work reduction*): odsetek zaoszczędzonych ewaluacji drzew [%]; większa = taniej.
# - **ΔAcc**: trafność metody − trafność pełnego lasu [pp]; ujemna = metoda gorsza.
# - **Dis**: odsetek próbek, na których metoda daje inną klasę niż pełny las [%];
#   **zgodność** (agree) = 1 − Dis.
# - **bal_acc**: średnia czułość klas; **macro_f1**: średnie F1 klas (każda klasa waży tyle samo);
#   **mcc**: wieloklasowy współczynnik Matthewsa (od −1 do 1).
# - **pi**: wymagany poziom zgodności z pełnym lasem.
# - **_top2**: metoda porównuje tylko klasę prowadzącą z drugą w kolejności, dlatego działa
#   przy każdej liczbie klas. Bez dopisku metoda liczy rozkład dla wszystkich klas naraz, co
#   jest wykonalne tylko dla kilku klas.

# %%
from analysis2.common.plots import Results
from analysis2.multiclass_analysis.data import SETUP

results = Results("multiclass", SETUP)

# %% [markdown]
# ## Krok 0 i T1: co analizujemy
#
# `00_methods`: wszystkie metody pliku, na ilu zbiorach mają wyniki i czy wchodzą do analizy
# (wchodzą tylko metody policzone na wszystkich zbiorach). T1: zbiory i jakość pełnego lasu.

# %%
results.show("00_methods.csv", "00_totals.csv", "00_sanity.csv", "T1_datasets.csv")

# %% [markdown]
# ## T2: wynik główny
#
# Ile drzew oszczędza metoda i ile traci na trafności i zgodności; średnia po przebiegach.

# %%
results.show_t2("wr_mean [%]", "d_acc_mean [pp]", "d_macro_f1_mean [pp]", "dis_mean [%]")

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
# ## Kompromis: oszczędność drzew a strata trafności
#
# Najlepsze metody leżą w prawym górnym rogu panelu. Linia ciągła = trafność pełnego lasu,
# przerywana = −0,5 pp. Mapa ciepła: te same liczby, zbiory od najłatwiejszego.

# %%
results.tradeoff("d_acc_mean [pp]")
results.heatmaps(order_by="acc_full [%]", quality="d_acc_mean [pp]")

# %% [markdown]
# ## T6: prędkość predykcji względem pełnego lasu
#
# Odcinek = IQR po lasach, kreska = mediana, romb = średnia. W pliku testowym czas to
# pojedynczy pomiar (`n_repeats = 1`), więc jest tylko orientacyjny.

# %%
results.speed()
