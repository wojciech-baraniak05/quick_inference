"""Tabele, które są tylko w analizie binarnej: kontrole poprawności i T1 (zbiory). Pozostałe
(T2, testy, S4, T6) są wspólne: analysis2/common/tables.py."""
import pandas as pd

from analysis2.binary_analysis.data import FULL
from analysis2.common.data import FOREST, SKLEARN
from analysis2.common.tables import default_forest


def sanity_checks(m: pd.DataFrame) -> pd.DataFrame:
    """Kontrole poprawności z liczbą naruszeń. Próbka po wszystkich T drzewach ma głos pełnego
    lasu, więc musi się z nim zgadzać, poza rf_sklearn i GLEE z głosowaniem miękkim."""
    full = m[m["method"] == FULL]
    soft = (m["method"] == SKLEARN) | m["params"].str.contains('"voting": "soft"')
    checks = {
        "0 <= work_reduction <= 1": ~m["wr"].between(0, 1),
        "full_voting uses all T trees": full["trees_min"] < full["T"],
        "samples after all T trees agree with full_voting (hard voting)":
            m.loc[~soft, "dis_all_trees"] > 0,
        "y_true identical within a forest": ~m["y_true_same"],
        "acc_full identical within a forest": m.groupby(FOREST)["correct_full"].nunique() > 1,
        "no NaN metrics": m[["acc", "agree", "wr", "bal_acc"]].isna().any(axis=1),
    }
    return pd.DataFrame([{"check": name, "checked": len(bad), "violations": int(bad.sum())}
                         for name, bad in checks.items()])


def datasets_t1(ds: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    """T1: zbiory z jakością pełnego lasu (las domyślny, średnia po przebiegach)."""
    full = default_forest(m[(m["method"] == FULL) & (m["train_set"] == "train")])
    quality = full.groupby("dataset")[["acc", "bal_acc", "mcc"]].mean().add_suffix("_full")
    t1 = ds.join(quality, on="dataset")
    t1["imbalanced"] = t1["minority_share"] < 0.2
    return t1.sort_values(["type", "acc_full"], ascending=False)
