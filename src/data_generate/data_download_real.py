"""Pobiera rzeczywiste zbiory danych z repozytorium UCI do data/real_data/{binary,multiclass,
regression}/ i zapisuje ich pochodzenie oraz wprowadzone zmiany w data/real_data/manifest.csv
(licencja CC BY 4.0 wymaga podania autorów i zmian).

    python src/data_generate/data_download_real.py                      # brakujące zbiory
    python src/data_generate/data_download_real.py --only adult,susy --force

Zbiór jest pomijany, gdy jego plik .parquet istnieje i ma wiersz w manifeście; --force pobiera
go ponownie. Lista zbiorów i ich przygotowanie: REGISTRY; wspólne przygotowanie: prepare."""
import argparse
import http.client
import io
import json
import sys
import time
import urllib.request
import zipfile
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SEED  # noqa: E402
from data_paths import REAL_DIR as DATA_DIR  # noqa: E402

UCI = "https://archive.ics.uci.edu/static/public"
UCI_API = "https://archive.ics.uci.edu/api/dataset?id="
LICENSE = "CC BY 4.0"
MIN_CLASS_ROWS = 100        # klasy z mniejszą liczbą wierszy są usuwane (prepare)
MANIFEST = DATA_DIR / "manifest.csv"


@dataclass(frozen=True)
class RealDataset:
    """Zbiór z UCI i jego przygotowanie.

    task: podfolder w data/real_data/ (binary / multiclass / regression); target: kolumna celu
    w ramce z loadera; drop: kolumny usuwane (identyfikatory, daty, wycieki celu); extra:
    kolumny zapisywane pod własną nazwą, które nie są cechami (pomija je drop_columns
    w configu); loader: wczytuje surową ramkę (domyślnie read_csv, czyli data.csv z UCI);
    target_fn: przekształcenie celu na końcu prepare (np. np.log1p); max_rows: limit wierszy;
    note: zmiany robione już przez loader, trafiają do opisu zmian w manifeście."""
    name: str
    task: str
    uci_id: int
    doi: str
    target: Hashable
    drop: Sequence[str] = ()
    extra: Sequence[str] = ()
    loader: Callable[["RealDataset"], pd.DataFrame] | None = None
    target_fn: Callable[[pd.Series], pd.Series] | None = None
    max_rows: int = 100_000
    note: str = ""

    @property
    def classification(self) -> bool:
        return self.task != "regression"


def fetch(url: str, attempts: int = 3) -> bytes:
    """Zawartość url. Serwer UCI bywa niestabilny (502, zerwane połączenie przy dużych
    plikach), więc nieudane pobranie jest powtarzane; ostatnia próba zgłasza błąd."""
    for attempt in range(1, attempts):
        try:
            with urllib.request.urlopen(url, timeout=600) as response:
                return response.read()
        except (http.client.HTTPException, OSError) as e:   # HTTPError, IncompleteRead, timeout
            print(f"  retry {attempt}/{attempts - 1} after {type(e).__name__}: {e}", flush=True)
            time.sleep(10 * attempt)
    with urllib.request.urlopen(url, timeout=600) as response:
        return response.read()


def uci_csv(spec: RealDataset) -> io.BytesIO:
    """data.csv zbioru z UCI, pobrany do pamięci."""
    return io.BytesIO(fetch(f"{UCI}/{spec.uci_id}/data.csv"))


def read_csv(spec: RealDataset) -> pd.DataFrame:
    """Domyślny loader: data.csv z UCI (ta sama wersja, którą pobiera pakiet ucimlrepo). "?"
    oznacza brak; białe znaki wokół nazw kolumn są usuwane (np. " shares" w online_news)."""
    df = pd.read_csv(uci_csv(spec), na_values="?", low_memory=False)
    return df.rename(columns=lambda c: c.strip())


def open_zip(spec: RealDataset, file: str) -> zipfile.ZipFile:
    """Archiwum zip zbioru z UCI, pobrane do pamięci."""
    return zipfile.ZipFile(io.BytesIO(fetch(f"{UCI}/{spec.uci_id}/{file}")))


def load_shuttle(spec: RealDataset) -> pd.DataFrame:
    # nagłówek data.csv ma 8 nazw, a wiersze 10 pól (9 cech + klasa); bez header=None pandas
    # zrobiłby z dwóch pierwszych kolumn indeks
    return pd.read_csv(uci_csv(spec), header=None, skiprows=1)


def load_occupancy(spec: RealDataset) -> pd.DataFrame:
    # data.csv to sklejone trzy pliki (datatraining, datatest, datatest2); nagłówki dwóch
    # ostatnich są w danych jako wiersze z id == "date" i przez nie wszystkie kolumny są napisami
    df = read_csv(spec)
    df = df[df["id"] != "date"]
    numeric = df.columns.drop("date")
    df[numeric] = df[numeric].apply(pd.to_numeric)
    return df.astype({"Occupancy": int})


def load_miniboone(spec: RealDataset) -> pd.DataFrame:
    # 1. wiersz: liczba przypadków sygnału i tła; dalej najpierw sygnał, potem tło.
    # -999 we wszystkich cechach oznacza brak pomiaru: NaN, więc prepare usuwa te wiersze
    with open_zip(spec, "miniboone+particle+identification.zip") as z, \
            z.open("MiniBooNE_PID.txt") as f:
        n_signal, n_background = map(int, f.readline().split())
        df = pd.read_csv(f, sep=r"\s+", header=None)
    if len(df) != n_signal + n_background:
        raise ValueError(f"MiniBooNE: {len(df)} rows, header says {n_signal} + {n_background}")
    df = df.replace(-999.0, np.nan)
    df["signal"] = np.repeat([1, 0], [n_signal, n_background])
    return df


def load_susy(spec: RealDataset) -> pd.DataFrame:
    # kolumna 0 to klasa (1.0 sygnał, 0.0 tło), dalej 18 cech
    with open_zip(spec, "susy.zip") as z:
        df = pd.read_csv(z.open("SUSY.csv.gz"), compression="gzip", header=None)
    return df.astype({0: int})


def load_sensorless(spec: RealDataset) -> pd.DataFrame:
    # tekst rozdzielony spacjami, bez nagłówka; ostatnia kolumna (48) to klasa 1..11
    with open_zip(spec, "dataset+for+sensorless+drive+diagnosis.zip") as z:
        return pd.read_csv(z.open("Sensorless_drive_diagnosis.txt"), sep=r"\s+", header=None)


def load_avila(spec: RealDataset) -> pd.DataFrame:
    # avila-tr i avila-ts to podział autorów zbioru; benchmark dzieli dane sam, więc są
    # złączone. Bez nagłówka, ostatnia kolumna (10) to kopista A..Y
    with open_zip(spec, "avila.zip") as z:
        parts = [pd.read_csv(z.open(f"avila/avila-{part}.txt"), header=None)
                 for part in ("tr", "ts")]
    return pd.concat(parts, ignore_index=True)


def load_protein(spec: RealDataset) -> pd.DataFrame:
    with open_zip(spec, "physicochemical+properties+of+protein+tertiary+structure.zip") as z:
        return pd.read_csv(z.open("CASP.csv"))


def load_year_msd(spec: RealDataset) -> pd.DataFrame:
    # bez nagłówka; kolumna 0 to rok wydania utworu (cel), dalej 90 cech barwy dźwięku
    with open_zip(spec, "yearpredictionmsd.zip") as z:
        return pd.read_csv(z.open("YearPredictionMSD.txt"), header=None)


def load_ct_slices(spec: RealDataset) -> pd.DataFrame:
    with open_zip(spec, "relative+location+of+ct+slices+on+axial+axis.zip") as z:
        return pd.read_csv(z.open("slice_localization_data.csv"))


SGEMM_RUNS = tuple(f"Run{i} (ms)" for i in range(1, 5))


def load_sgemm(spec: RealDataset) -> pd.DataFrame:
    # cztery pomiary czasu tego samego jądra; celem jest ich średnia (kolumna "Run (ms)")
    with open_zip(spec, "sgemm+gpu+kernel+performance.zip") as z:
        df = pd.read_csv(z.open("sgemm_product.csv"))
    df["Run (ms)"] = df[list(SGEMM_RUNS)].mean(axis=1)
    return df


REGISTRY: list[RealDataset] = [
    # --- binary
    RealDataset("adult", "binary", 2, "10.24432/C5XW20", "income",
                note='"?" w kolumnach kategorycznych jako brak (NaN)'),
    RealDataset("bank_marketing", "binary", 222, "10.24432/C5K306", "y",
                drop=("duration",),
                note="duration to czas rozmowy, znany dopiero po niej (wyciek celu)"),
    RealDataset("magic", "binary", 159, "10.24432/C52C8B", "class"),
    RealDataset("credit_default", "binary", 350, "10.24432/C55S3H", "Y", drop=("ID",)),
    RealDataset("miniboone", "binary", 199, "10.24432/C5QC87", "signal",
                loader=load_miniboone,
                note="klasa z pozycji wiersza (1 = sygnał, 0 = tło); "
                     "-999 (brak pomiaru) jako NaN"),
    RealDataset("susy", "binary", 279, "10.24432/C54606", 0, loader=load_susy),
    RealDataset("eeg_eye_state", "binary", 264, "10.24432/C57G7J", "eyeDetection"),
    RealDataset("occupancy", "binary", 357, "10.24432/C5X01N", "Occupancy",
                drop=("id", "date"), loader=load_occupancy,
                note="usunięte powtórzone nagłówki sklejonych plików"),
    RealDataset("online_shoppers", "binary", 468, "10.24432/C5F88Q", "Revenue"),
    RealDataset("phishing", "binary", 327, "10.24432/C51W2X", "result"),
    RealDataset("census_kdd", "binary", 117, "10.24432/C5N30T", "income",
                drop=("MARSUPWRT",),
                note="data.csv zawiera tylko część treningową (199 523 z 299 285 wierszy); "
                     "MARSUPWRT to waga próby, nie cecha"),
    # --- multiclass
    RealDataset("shuttle", "multiclass", 148, "10.24432/C5WS31", 9, loader=load_shuttle,
                note="nagłówek data.csv pominięty (8 nazw przy 10 polach)"),
    RealDataset("covertype", "multiclass", 31, "10.24432/C50K5N", "Cover_Type"),
    RealDataset("letter", "multiclass", 59, "10.24432/C5ZP40", "lettr"),
    RealDataset("pendigits", "multiclass", 81, "10.24432/C5MG6K", "Class"),
    RealDataset("dry_bean", "multiclass", 602, "10.24432/C50S4B", "Class"),
    RealDataset("sensorless_drive", "multiclass", 325, "10.24432/C5VP5F", 48,
                loader=load_sensorless),
    RealDataset("connect4", "multiclass", 26, "10.24432/C59P43", "class"),
    RealDataset("avila", "multiclass", 459, "10.24432/C5K02X", 10, loader=load_avila,
                note="złączone avila-tr i avila-ts"),
    # --- regression
    RealDataset("gas_turbine", "regression", 551, "10.24432/C5WC95", "NOX",
                extra=("year", "CO"), note="year i drugi cel CO zapisane jako kolumny dodatkowe"),
    RealDataset("bike_sharing", "regression", 275, "10.24432/C5W894", "cnt",
                drop=("instant", "dteday", "casual", "registered"),
                note="plik godzinowy; casual + registered = cnt (wyciek celu)"),
    RealDataset("superconductivity", "regression", 464, "10.24432/C53P47", "critical_temp"),
    RealDataset("protein", "regression", 265, "10.24432/C5QW3H", "RMSD", loader=load_protein),
    RealDataset("online_news", "regression", 332, "10.24432/C5NS3V", "shares",
                drop=("url", "timedelta"), target_fn=np.log1p,
                note="spacje na początku nazw kolumn usunięte"),
    RealDataset("appliances_energy", "regression", 374, "10.24432/C5VC8G", "Appliances",
                drop=("date",)),
    RealDataset("beijing_pm25", "regression", 381, "10.24432/C5JS49", "pm2.5", drop=("No",)),
    RealDataset("year_msd", "regression", 203, "10.24432/C50K61", 0, loader=load_year_msd),
    RealDataset("ct_slices", "regression", 206, "10.24432/C5CP6G", "reference",
                drop=("patientId",), loader=load_ct_slices),
    RealDataset("sgemm", "regression", 440, "10.24432/C5MK70", "Run (ms)",
                drop=SGEMM_RUNS, loader=load_sgemm, target_fn=np.log,
                note="cel = średnia Run1..Run4"),
]


def prepare(df: pd.DataFrame, spec: RealDataset,
            seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Wspólne przygotowanie surowej ramki: (ramka, info).

    Kolejno: usuwa kolumny spec.drop; bool -> int; w klasyfikacji normalizuje etykiety-napisy
    (białe znaki i końcowa kropka, np. ">50K." w adult); usuwa wiersze z NaN w kolumnach
    liczbowych albo w celu (NaN w kolumnach kategorycznych zostaje, load_dataset daje mu kod
    -1); usuwa klasy mające < MIN_CLASS_ROWS wierszy i koduje pozostałe jako 0..l-1 w porządku
    rosnącym; przycina do spec.max_rows wierszy (w klasyfikacji losowanie warstwowe, czyli
    proporcje klas zachowane z dokładnością do 1 wiersza; ziarno seed); stosuje spec.target_fn.
    Wiersze zachowują kolejność z pliku.

    info: rows_raw, rows, n_classes (None w regresji), label_map {etykieta: kod} i changes
    (opisy zmian do manifestu)."""
    rows_raw = len(df)
    changes = [spec.note] if spec.note else []
    df = df.drop(columns=list(spec.drop))
    if spec.drop:
        changes.append(f"usunięte kolumny: {', '.join(map(str, spec.drop))}")

    bools = list(df.select_dtypes("bool").columns)
    if bools:
        df = df.astype(dict.fromkeys(bools, int))
        changes.append(f"bool -> int: {', '.join(map(str, bools))}")

    target = spec.target
    if spec.classification and not pd.api.types.is_numeric_dtype(df[target]):
        labels = df[target].str.strip().str.rstrip(".")
        if not labels.equals(df[target]):
            changes.append("etykiety: usunięte białe znaki i końcowa kropka")
        df[target] = labels

    numeric = list(df.select_dtypes("number").columns)
    complete = df[numeric].notna().all(axis=1) & df[target].notna()
    if not complete.all():
        changes.append(f"usunięte wiersze z brakami w kolumnach liczbowych lub w celu: "
                       f"{(~complete).sum()}")
        df = df[complete]

    label_map: dict[str, int] = {}
    n_classes = None
    if spec.classification:
        counts = df[target].value_counts()
        small = counts[counts < MIN_CLASS_ROWS].sort_index()
        if len(small):
            changes.append(f"usunięte klasy mające < {MIN_CLASS_ROWS} wierszy: "
                           + ", ".join(f"{label} ({n})" for label, n in small.items()))
            df = df[~df[target].isin(small.index)]
        classes = sorted(df[target].unique())
        label_map = {str(label): code for code, label in enumerate(classes)}
        df[target] = df[target].map({label: code for code, label in enumerate(classes)})
        n_classes = len(classes)

    if len(df) > spec.max_rows:
        if spec.classification:
            keep, _ = train_test_split(np.arange(len(df)), train_size=spec.max_rows,
                                       stratify=df[target], random_state=seed)
            how = "losowanie warstwowe"
        else:
            keep = np.random.default_rng(seed).choice(len(df), spec.max_rows, replace=False)
            how = "losowanie proste"
        changes.append(f"przycięte z {len(df)} do {spec.max_rows} wierszy ({how}, seed {seed})")
        df = df.iloc[np.sort(keep)]

    if spec.target_fn is not None:
        df[target] = spec.target_fn(df[target])
        changes.append(f"cel: {spec.target_fn.__name__}({target})")

    info = dict(rows_raw=rows_raw, rows=len(df), n_classes=n_classes, label_map=label_map,
                changes=changes)
    return df.reset_index(drop=True), info


def save(df: pd.DataFrame, target: Hashable, subdir: str, name: str,
         extra: Sequence[str] = ()) -> None:
    """Zapisuje df jako data/real_data/{subdir}/{name}.parquet: cechy f0, f1, ..., cel target;
    kolumny extra zostają pod oryginalną nazwą (nie są cechami)."""
    y = df.pop(target).rename("target")
    features = df.drop(columns=list(extra))
    features.columns = [f"f{i}" for i in range(features.shape[1])]
    df = pd.concat([features, df[list(extra)], y], axis=1)
    out_dir = DATA_DIR / subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / f"{name}.parquet", index=False)
    n_features = df.shape[1] - 1 - len(extra)
    extra_cols = f" (+{', '.join(extra)})" if extra else ""
    classes = "" if subdir == "regression" else f", {y.nunique()} classes"
    print(f"saved {subdir}/{name}.parquet: {len(df):,} rows, {n_features} features"
          f"{extra_cols}{classes}")


def uci_metadata(spec: RealDataset) -> dict[str, Any]:
    """Autorzy, rok i adres strony zbioru z API UCI; ostrzega, gdy DOI różni się od spec.doi."""
    data = json.loads(fetch(f"{UCI_API}{spec.uci_id}"))["data"]
    if data.get("dataset_doi") != spec.doi:
        print(f"warning: {spec.name}: UCI DOI {data.get('dataset_doi')} != {spec.doi}")
    return dict(url=data.get("repository_url") or "",
                creators="; ".join(data.get("creators") or []),
                year=data.get("year_of_dataset_creation") or "")


def load_manifest() -> dict[str, dict[str, Any]]:
    """Wiersze manifestu po nazwie zbioru (pusty słownik, gdy pliku nie ma)."""
    if not MANIFEST.exists():
        return {}
    table = pd.read_csv(MANIFEST, dtype=str, keep_default_na=False)
    return {row["name"]: row for row in table.to_dict("records")}


def write_manifest(rows: dict[str, dict[str, Any]]) -> None:
    """Manifest w kolejności REGISTRY; wiersze zbiorów spoza REGISTRY są pomijane. Zapis przez
    plik tymczasowy i podmianę: przerwanie w trakcie zapisu nie psuje istniejącego manifestu."""
    ordered = [rows[s.name] for s in REGISTRY if s.name in rows]
    tmp = MANIFEST.with_suffix(".tmp")
    pd.DataFrame(ordered).to_csv(tmp, index=False)
    tmp.replace(MANIFEST)


def download(spec: RealDataset) -> dict[str, Any]:
    """Pobiera, przygotowuje i zapisuje jeden zbiór; zwraca jego wiersz manifestu."""
    df, info = prepare((spec.loader or read_csv)(spec), spec, SEED)
    n_features = df.shape[1] - 1 - len(spec.extra)
    save(df, spec.target, spec.task, spec.name, spec.extra)
    label_map = json.dumps(info["label_map"], ensure_ascii=False) if info["label_map"] else ""
    return dict(name=spec.name, task=spec.task,
                path=f"{DATA_DIR.name}/{spec.task}/{spec.name}.parquet", uci_id=spec.uci_id,
                doi=spec.doi, license=LICENSE, **uci_metadata(spec), rows_raw=info["rows_raw"],
                rows=info["rows"], n_features=n_features,
                n_classes="" if info["n_classes"] is None else info["n_classes"],
                label_map=label_map, changes="; ".join(info["changes"]), seed=SEED)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", help="comma-separated dataset names (default: all)")
    parser.add_argument("--force", action="store_true",
                        help="download again datasets that are already present")
    args = parser.parse_args(argv)

    specs = REGISTRY
    if args.only:
        names = [n.strip() for n in args.only.split(",") if n.strip()]
        known = {s.name for s in REGISTRY}
        if unknown := [n for n in names if n not in known]:
            parser.error(f"unknown datasets: {', '.join(unknown)}; "
                         f"available: {', '.join(s.name for s in REGISTRY)}")
        specs = [s for s in REGISTRY if s.name in names]

    manifest = load_manifest()
    failed = []
    for spec in specs:
        path = DATA_DIR / spec.task / f"{spec.name}.parquet"
        if path.exists() and spec.name in manifest and not args.force:
            print(f"skipping {spec.task}/{spec.name}.parquet: already downloaded (--force to redo)")
            continue
        print(f"downloading {spec.name} (UCI {spec.uci_id}) ...", flush=True)
        try:
            manifest[spec.name] = download(spec)
        except Exception as e:      # jeden niedostępny zbiór nie zatrzymuje pozostałych
            print(f"error: {spec.name}: {type(e).__name__}: {e}")
            failed.append(spec.name)
            continue
        write_manifest(manifest)    # po każdym zbiorze, żeby przerwanie nie gubiło gotowych

    if failed:
        sys.exit(f"failed: {', '.join(failed)} (run again with --only {','.join(failed)})")


if __name__ == "__main__":
    main()
