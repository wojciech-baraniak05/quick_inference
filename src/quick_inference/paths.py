"""Katalogi danych projektu w jednym miejscu. Wszystkie ścieżki są bezwzględne, liczone od
katalogu głównego repozytorium (src/quick_inference/ -> dwa poziomy wyżej), więc nie zależą
od katalogu roboczego. Wymaga instalacji edytowalnej (pip install -e .), w której pakiet
zostaje w repozytorium.

    data/
      generated/{binary,multiclass,regression}/   zbiory syntetyczne (datasets/generate.py)
      real_data/{binary,multiclass,regression}/   zbiory rzeczywiste (datasets/download.py)
      results/                                    pliki wyników benchmarku (out_file)
        report/                                   raport analysis/report.py
      tablice/                                    tablice progów IB pruning (w gicie)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
GENERATED_DIR = DATA_DIR / "generated"
REAL_DIR = DATA_DIR / "real_data"
RESULTS_DIR = DATA_DIR / "results"
REPORT_DIR = RESULTS_DIR / "report"
TABLE_DIR = DATA_DIR / "tablice"
