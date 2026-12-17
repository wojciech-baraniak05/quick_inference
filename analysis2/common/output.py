"""Zapis tabel do CSV w czytelnych jednostkach: odsetki w procentach z dopiskiem [%], różnice
w punktach procentowych [pp], zaokrąglone do 2 miejsc
(ΔR² do 4)."""
import re
from pathlib import Path

import pandas as pd

PP = re.compile(r"^(d_acc|d_bal_acc|d_macro_f1|d_r2|mean_diff|diff_lo|diff_hi)(_|$)")
PERCENT = re.compile(r"^(acc|bal_acc|macro_f1|r2|rmse_rel|dev|agree|dis|wr|worst_agree|share|"
                     r"minority_share)(_|$)")
KEEP_EXACT = {"p", "p_holm", "min_possible_p"}           # p-wartości bez zaokrąglania


def readable(table: pd.DataFrame) -> pd.DataFrame:
    """Kolumny odsetków x 100 z dopiskiem [%], różnice x 100 z [pp], reszta liczb do 4 miejsc."""
    out = table.copy()
    for col in table.select_dtypes("number").columns:
        if table[col].dtype == bool or col in KEEP_EXACT:
            continue
        if PP.match(col) or PERCENT.match(col):
            unit = "pp" if PP.match(col) else "%"
            digits = 4 if col.startswith("d_r2") else 2             # ΔR² jest rzędu 0.01 pp
            out[col] = (table[col] * 100).round(digits)
            out = out.rename(columns={col: f"{col} [{unit}]"})
        elif table[col].dtype.kind == "f":
            out[col] = table[col].round(4)
    return out


def save(table: pd.DataFrame, path: Path) -> None:
    readable(table).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  {path.name}: {len(table)} rows")
