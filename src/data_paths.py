"""Katalogi danych projektu w jednym miejscu. Wszystkie ścieżki są bezwzględne, liczone od
katalogu głównego repozytorium (tego z src/), więc nie zależą od katalogu roboczego.

    data/
      generated/{binary,multiclass,regression}/   zbiory syntetyczne (generate_datasets.py)
      real_data/{binary,multiclass,regression}/   zbiory rzeczywiste (data_download_real.py)
      results/                                    pliki wyników benchmarku (out_file)
        report/                                   raport analysis/report.py
      tablice/                                    tablice progów IB pruning (w gicie)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
GENERATED_DIR = DATA_DIR / "generated"
REAL_DIR = DATA_DIR / "real_data"
RESULTS_DIR = DATA_DIR / "results"
REPORT_DIR = RESULTS_DIR / "report"
TABLE_DIR = DATA_DIR / "tablice"
