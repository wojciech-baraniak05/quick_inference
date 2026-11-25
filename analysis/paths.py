"""Katalog główny repozytorium i src na sys.path, żeby skrypty z analysis/ widziały pakiety
benchmarking, methods i config. Importowany na początku modułów, które z nich korzystają."""
import sys
from pathlib import Path


def find_root() -> Path:
    """Katalog główny repozytorium (ten z analysis/metrics.py i src/): od pliku, a gdy
    __file__ nie istnieje (Interactive Window), od katalogu roboczego w górę."""
    starts = [Path(__file__).resolve().parent] if "__file__" in globals() else []
    starts.append(Path.cwd().resolve())
    for start in starts:
        for p in (start, *start.parents):
            if (p / "analysis" / "metrics.py").exists() and (p / "src").is_dir():
                return p
    raise FileNotFoundError("repository root (directory with analysis/ and src/) not found")


ROOT = find_root()
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
