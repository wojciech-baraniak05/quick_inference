"""Dane wejściowe analizy regresji: plik wyników, wybrane metody i metryki przebiegów.

Metoda regresyjna obiecuje, że jej wynik różni się od średniej pełnego lasu o najwyżej delta
z prawdopodobieństwem pi. Zgodność (agree) to więc odsetek próbek z |y - y_full| <= delta.
Delta zależy od wariantu (delta_std), dlatego metody o różnych deltach porównuje się przez
odchylenie od pełnego lasu (dev), które od delty nie zależy."""
import numpy as np
import pandas as pd

from analysis2.common.data import FOREST, Setup, forest_key
from analysis2.common.tables import default_forest
from benchmark.paths import RESULTS_DIR

# ------------------------------------------------------------------------------------------
# ustawienia pliku wyników: przy innym pliku zmienia się tylko ta część
# ------------------------------------------------------------------------------------------
RESULTS = RESULTS_DIR / "report" / "regression_t201.parquet"     # plik testowy: 1 seed x 2 foldy
TIME_RESULTS = RESULTS                  # docelowo osobny plik celu CZAS (n_repeats > 1)
TREES = 201                             # tylko lasy z tyloma drzewami
PI = 95                                 # poziom pi wariantów [%]
# kolejność = kolejność w tabelach i na wykresach
METHODS = [f"GLEEREG_pi{PI}_ds0.01", f"GLEEREG_pi{PI}_ds0.05", f"GLEEREG_pi{PI}_ds0.1",  # delta
           f"OWNREG_toob5_pi{PI}_ds0.05", f"OWNREG_toob10_pi{PI}_ds0.05",                # t_oob
           f"OWNREG_toob20_pi{PI}_ds0.05", f"OWNREG_toob50_pi{PI}_ds0.05",
           "metoda"]                                             # own_reg: t_oob = 5, t_min = 10
PROPOSED = f"OWNREG_toob5_pi{PI}_ds0.05"    # metoda własna: porównania parami są względem niej

FULL = "full_averaging"                 # pełny las (średnia wszystkich drzew)
FAMILIES = {"glee_reg": "GLEEREG", "own_reg": "OWNREG"}
SETUP = Setup(full=FULL, methods=METHODS, proposed=PROPOSED,
              metrics=["r2", "d_r2", "rmse", "rmse_rel", "agree", "wr", "dev"],
              bounded={"wr"}, quality="d_r2",
              tests={"wr": True, "d_r2": True, "dev": False}, distance="dev")


# ------------------------------------------------------------------------------------------
# metryki jednego lasu
# ------------------------------------------------------------------------------------------
def forest_counts(frame: pd.DataFrame) -> list[dict]:
    """Wiersz na metodę jednego lasu: rmse i r2 względem y_true, dev = RMSE względem pełnego
    lasu / odchylenie standardowe y_true, próbki w granicach delta od pełnego lasu, suma
    n_used, próbki po wszystkich T drzewach różne od pełnego lasu (kontrola poprawności)."""
    full = frame[frame["method"] == FULL].iloc[0]
    y_true, y_full = np.asarray(full["y_true"]), np.asarray(full["y_pred"])
    std = y_true.std()
    rows = []
    for _, r in frame.iterrows():
        y, used = np.asarray(r["y_pred"]), np.asarray(r["n_used"])
        gap = np.abs(y - y_full)
        delta = 0.0 if pd.isna(r["delta"]) else r["delta"]       # metody odniesienia: bez delty
        rounding = 1e-9 * (np.abs(y_full) + std)                 # średnie w innej kolejności
        rmse = np.sqrt(((y - y_true) ** 2).mean())
        rows.append({**forest_key(full), "method": r["method"], "method_type": r["method_type"],
                     "params": r["params"], "pi": r["pi"], "delta": r["delta"], "T": int(r["T"]),
                     "n_train": int(r["n_train"]), "n": len(y),
                     "y_true_same": np.array_equal(np.asarray(r["y_true"]), y_true),
                     "y_std": std, "rmse": rmse, "r2": 1 - (rmse / std) ** 2,
                     "dev": np.sqrt((gap ** 2).mean()) / std,
                     "n_agree": int((gap <= delta + rounding).sum()),
                     "trees_sum": int(used.sum()), "trees_min": int(used.min()),
                     "dis_all_trees": int(((used == r["T"]) & (gap > rounding)).sum())})
    return rows


def run_metrics(c: pd.DataFrame) -> pd.DataFrame:
    """Metryki przebiegu (wiersz na las i metodę): agree (odsetek próbek w granicach delta od
    pełnego lasu), wr = 1 - średnie n_used / T (work reduction), d_r2 = r2 - r2 pełnego lasu,
    rmse_rel = rmse / rmse pełnego lasu - 1."""
    m = c.copy()
    m["family"] = m["method_type"].map(FAMILIES)
    m["agree"] = m["n_agree"] / m["n"]
    m["wr"] = 1 - m["trees_sum"] / (m["T"] * m["n"])
    m["test_train_ratio"] = m["n"] / m["n_train"]
    full = m[m["method"] == FULL].set_index(FOREST)
    m = m.join(full[["r2", "rmse"]].add_suffix("_full"), on=FOREST)
    m["d_r2"] = m["r2"] - m["r2_full"]
    m["rmse_rel"] = m["rmse"] / m["rmse_full"] - 1
    return m


def soft_vote(m: pd.DataFrame) -> pd.Series:
    """W regresji nie ma głosowania, więc kontrola zgodności dotyczy każdej metody."""
    return pd.Series(False, index=m.index)


# ------------------------------------------------------------------------------------------
# T1: zbiory
# ------------------------------------------------------------------------------------------
def generator_columns(params: dict) -> dict:
    """Czynniki generowania zbioru syntetycznego."""
    return {"n_informative": params.get("n_informative"), "noise": params.get("noise"),
            "outliers": str(params["outliers"]) if "outliers" in params else None}


def datasets_t1(ds: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """T1: zbiory z odchyleniem standardowym celu i jakością pełnego lasu (średnie po
    przebiegach)."""
    full = default_forest(m[m["method"] == FULL]).groupby("dataset")
    scores = full[["y_std", "r2", "rmse"]].mean().rename(
        columns={"r2": "r2_full", "rmse": "rmse_full"})
    return ds.join(scores, on="dataset").sort_values(["type", "r2_full"], ascending=False)
