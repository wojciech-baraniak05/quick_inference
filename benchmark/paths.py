"""Katalogi danych badań w jednym miejscu. Ścieżki są bezwzględne, liczone od katalogu
głównego repozytorium (katalog nad benchmark/), więc nie zależą od katalogu roboczego.

    data/
      generated/{binary,multiclass,regression}/   zbiory syntetyczne (data_generate/generate.py)
      real_data/{binary,multiclass,regression}/   zbiory rzeczywiste (data_generate/download.py)
      results/                                    pliki wyników benchmarku (out_file)
        report/                                   raport analysis/report.py

Tablice progów IB pruning są w bibliotece (src/quick_inference/tables/)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
GENERATED_DIR = DATA_DIR / "generated"
REAL_DIR = DATA_DIR / "real_data"
RESULTS_DIR = DATA_DIR / "results"
REPORT_DIR = RESULTS_DIR / "report"
