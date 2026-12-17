"""Dane wejściowe analizy wieloklasowej: plik wyników, wybrane metody i metryki przebiegów."""
import numpy as np
import pandas as pd

from analysis2.common.data import FOREST, SKLEARN, Setup, forest_key
from analysis2.common.tables import default_forest
from benchmark.paths import RESULTS_DIR

# ------------------------------------------------------------------------------------------
# ustawienia pliku wyników: przy innym pliku zmienia się tylko ta część
# ------------------------------------------------------------------------------------------
RESULTS = RESULTS_DIR / "report" / "multiclass_t201.parquet"     # plik testowy: 1 seed x 2 foldy
TIME_RESULTS = RESULTS                  # docelowo osobny plik celu CZAS (n_repeats > 1)
TREES = 201                             # tylko lasy z tyloma drzewami
PI = 95                                 # poziom pi wariantów [%]
# każda metoda musi mieć wyniki na każdym zbiorze, stąd IB / HYPER / OWN tylko w wersji _top2
# (działa przy każdej liczbie klas); kolejność = kolejność w tabelach i na wykresach
METHODS = [f"HYPER_pi{PI}_top2", f"OWN_lam0.5_pi{PI}_top2", f"GLEE_pi{PI}_rand", "MARGIN_k0"]
PROPOSED = f"OWN_lam0.5_pi{PI}_top2"    # metoda własna: porównania parami są względem niej

FULL = "full_voting"                    # pełny las (głosowanie twarde): odniesienie porównań
FAMILIES = {"ib_pruning": "IB", "hyper": "HYPER", "glee": "GLEE", "margin": "MARGIN",
            "margin_pi": "MARGIN_PI", "margin_wc": "MARGIN_WC", "own": "OWN"}
SETUP = Setup(full=FULL, methods=METHODS, proposed=PROPOSED,
              metrics=["acc", "d_acc", "bal_acc", "d_bal_acc", "macro_f1", "d_macro_f1",
                       "mcc", "d_mcc", "agree", "wr", "dis"],
              bounded={"wr", "dis"}, quality="d_acc",
              tests={"wr": True, "d_acc": True, "dis": False}, distance="dis")


# ------------------------------------------------------------------------------------------
# metryki jednego lasu
# ------------------------------------------------------------------------------------------
def quality(confusion: np.ndarray) -> dict:
    """Jakość z macierzy pomyłek (wiersze: klasa prawdziwa, kolumny: predykcja).

    bal_acc: średnia czułość klas obecnych w y_true; macro_f1: średnie F1 = 2 tp / (n prawdziwych
    + n przewidzianych) po klasach; mcc: wieloklasowy współczynnik Matthewsa (Gorodkin 2004)."""
    C = confusion.astype(float)
    n, tp, true, pred = C.sum(), np.diag(C), C.sum(axis=1), C.sum(axis=0)
    used = true + pred > 0
    mcc_denominator = np.sqrt((n**2 - (true**2).sum()) * (n**2 - (pred**2).sum()))
    return {"acc": tp.sum() / n,
            "bal_acc": (tp[true > 0] / true[true > 0]).mean(),
            "macro_f1": (2 * tp[used] / (true + pred)[used]).mean(),
            "mcc": ((n * tp.sum() - true @ pred) / mcc_denominator
                    if mcc_denominator > 0 else 0.0)}


def forest_counts(frame: pd.DataFrame) -> list[dict]:
    """Wiersz na metodę jednego lasu: jakość, zgodne z full_voting, suma n_used, próbki po
    wszystkich T drzewach niezgodne z pełnym lasem (kontrola poprawności)."""
    full = frame[frame["method"] == FULL].iloc[0]
    y_true, y_full = np.asarray(full["y_true"]), np.asarray(full["y_pred"])
    classes = np.unique(np.concatenate([y_true, *frame["y_pred"]]))
    l, true_idx = len(classes), np.searchsorted(classes, y_true)
    class_sizes = np.unique(y_true, return_counts=True)[1]
    rows = []
    for _, r in frame.iterrows():
        y, used = np.asarray(r["y_pred"]), np.asarray(r["n_used"])
        agree = y == y_full
        cells = true_idx * l + np.searchsorted(classes, y)
        confusion = np.bincount(cells, minlength=l * l).reshape(l, l)
        rows.append({**forest_key(full), "method": r["method"], "method_type": r["method_type"],
                     "params": r["params"], "pi": r["pi"], "T": int(r["T"]),
                     "n_classes": int(r["l"]), "minority_share": class_sizes.min() / len(y_true),
                     "n_train": int(r["n_train"]), "n": len(y),
                     "y_true_same": np.array_equal(np.asarray(r["y_true"]), y_true),
                     **quality(confusion),
                     "n_agree": int(agree.sum()), "trees_sum": int(used.sum()),
                     "trees_min": int(used.min()),
                     "dis_all_trees": int(((used == r["T"]) & ~agree).sum())})
    return rows


def run_metrics(c: pd.DataFrame) -> pd.DataFrame:
    """Metryki przebiegu (wiersz na las i metodę): agree (zgodność z pełnym lasem),
    dis = 1 - agree, wr = 1 - średnie n_used / T (work reduction), jakość i d_* = jej różnica
    z pełnym lasem."""
    m = c.copy()
    m["family"] = m["method_type"].map(FAMILIES)
    m["agree"] = m["n_agree"] / m["n"]
    m["dis"] = 1 - m["agree"]
    m["wr"] = 1 - m["trees_sum"] / (m["T"] * m["n"])
    m["test_train_ratio"] = m["n"] / m["n_train"]
    full = m[m["method"] == FULL].set_index(FOREST)
    for metric in ["acc", "bal_acc", "macro_f1", "mcc"]:
        m = m.join(full[metric].rename(f"{metric}_full"), on=FOREST)
        m[f"d_{metric}"] = m[metric] - m[f"{metric}_full"]
    return m


def soft_vote(m: pd.DataFrame) -> pd.Series:
    """Metody, których głos po wszystkich drzewach może się różnić od głosowania twardego."""
    return (m["method"] == SKLEARN) | m["params"].str.contains('"voting": "soft"')


# ------------------------------------------------------------------------------------------
# T1: zbiory
# ------------------------------------------------------------------------------------------
def generator_columns(params: dict) -> dict:
    """Czynniki generowania zbioru syntetycznego (domyślne wartości sklearn)."""
    return {"n_informative": params.get("n_informative"),
            "label_noise": params.get("flip_y", 0.01), "class_sep": params.get("class_sep", 1.0),
            "outliers": str(params["outliers"]) if "outliers" in params else None}


def datasets_t1(ds: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """T1: zbiory z liczbą klas, udziałem najrzadszej klasy (średnia z części testowych)
    i jakością pełnego lasu (las domyślny, średnia po przebiegach)."""
    full = default_forest(m[m["method"] == FULL]).groupby("dataset")
    classes = full[["n_classes", "minority_share"]].mean().astype({"n_classes": int})
    scores = full[["acc", "bal_acc", "macro_f1", "mcc"]].mean().add_suffix("_full")
    t1 = ds.join(classes, on="dataset").join(scores, on="dataset")
    return t1.sort_values(["type", "acc_full"], ascending=False)
