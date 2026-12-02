"""Metryki dokumentu wymagań (WF-05, WF-06) i kalibracja progów (warunek WF-07) liczone
z pliku wyników benchmarku. Używane przez analysis/report.py; nie zależy od matplotlib.

Plik wyników ma tylko dane surowe (y_true, y_pred, n_used, time_s), więc wszystko liczy
się tutaj, wiersz na (przebieg, scenariusz, metoda):

- jakość (WF-05) - klasyfikacja: accuracy, balanced accuracy, precision, recall, F-score,
  average precision; w binarnej dla klasy mniejszościowej zbioru (klasa „pozytywna”),
  w wieloklasowej uśrednione makro. Regresja: MSE, MAE, R^2;
- koszt i wierność (WF-06) - czas, ms na próbkę, średnia liczba drzew, przyspieszenie
  względem pełnego zespołu (własna implementacja) i względem rf.predict (rf_sklearn),
  odsetek predykcji zgodnych z pełnym zespołem. W regresji predykcja jest zgodna, gdy jej
  błąd względny wobec pełnego zespołu nie przekracza eps (wizja systemu).

Average precision: z rozkładu głosów odpytanych drzew (kolumna y_proba, zapisywana przez
benchmark przy save_proba = true; liczona poza pomiarem czasu i używana tylko tutaj, do
metryk). Gdy pliku jej nie ma (starsze wyniki; do 2026-11-28 także scenariusz online), AP
liczona jest z twardych predykcji (wynik 0/1 dla klasy): AP = R * P + (1 - R) * częstość klasy. Kolumna ap_source
mówi, które źródło użyto; avg_precision_hard jest zawsze."""
import sys
import zlib
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parent))

from paths import ROOT  # noqa: E402  (też: src na sys.path)
from metrics import REF_FULL, REF_FULL_REG, REF_RF  # noqa: E402
from tradeoff import families  # noqa: E402
from benchmarking import ARRAY_COLS, INDEX_COLS, proba_matrix, run_columns  # noqa: E402

REFS = (REF_RF, REF_FULL, REF_FULL_REG)
GROUPS = ("binary", "multiclass", "regression")
TEST_GROUPS = {"classification": ("binary", "multiclass"), "regression": ("regression",)}

QUALITY = {"classification": ["accuracy", "balanced_accuracy", "precision", "recall", "f1",
                              "avg_precision"],
           "regression": ["mse", "mae", "r2"]}
COST = ["time_s", "ms_per_sample", "trees_mean", "trees_min", "trees_frac", "speedup_vs_full",
        "speedup_vs_rf"]
# agree_full_minclass: najgorsza klasa przewidziana przez pełny las. Gwarancja pi w HYPER
# i metodach własnych jest średnią po próbkach, więc klasa rzadka może tracić dużo mimo
# agree_full bliskiego 1
AGREE = ["agree_full", "agree_full_minclass", "agree_rf", "agree_delta"]


def minclass_agreement(agree: np.ndarray, y_ref: np.ndarray) -> float:
    """Najmniejsza po klasach zgodność wśród próbek, którym odniesienie przypisuje tę klasę."""
    return float(min(agree[y_ref == c].mean() for c in np.unique(y_ref)))


def full_ref(task: str) -> str:
    return REF_FULL_REG if task == "regression" else REF_FULL


# --------------------------------------------------------------------------------------
# wczytanie
# --------------------------------------------------------------------------------------
def load_results(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Pliki wyników złączone w jedną tabelę z kolumnami group (binary / multiclass /
    regression) i ds (zbiór, z ustawieniami, jeśli w pliku są dwa warianty tego samego
    zbioru, np. dwa max_depth)."""
    frames = [pd.read_parquet(p) for p in paths]
    if not frames:
        raise ValueError("load_results: no result files")
    raw = pd.concat(frames, ignore_index=True)
    # pliki sprzed walidacji krzyżowej (bez folds / fold): jeden podział train/test na seed
    for c in ("folds", "fold"):
        raw[c] = (raw[c] if c in raw else pd.Series(np.nan, index=raw.index)).fillna(0)
        raw[c] = raw[c].astype(int)
    raw["group"] = np.where(raw["task"] == "regression", "regression",
                            np.where(raw["l"] == 2, "binary", "multiclass"))
    raw["ds"] = dataset_labels(raw)
    return raw


def dataset_labels(raw: pd.DataFrame) -> pd.Series:
    """Nazwa zbioru, a gdy w obrębie zbioru zmienia się ustawienie przebiegu (poza seedem,
    foldem, liczbami próbek, które różnią się o 1 między foldami, i forest_data, który dzieli
    metody, a nie zbiory), z dopiskiem tego ustawienia."""
    skip = {"dataset", "seed", "fold", "task", "l", "forest_data", "n_train", "n_test",
            "n_online", "group", "ds"}
    varying = [c for c in run_columns(raw) if c not in skip
               and raw.groupby(["task", "dataset"])[c].nunique(dropna=False).max() > 1]
    label = raw["dataset"].astype(str)
    for c in varying:
        label = label + f" {c}=" + raw[c].astype(str)
    return label


CALIB_COLS = ("calib_member", "calib_status", "calib_val_agree")    # kolumny calibrate()


def _run_cols(raw: pd.DataFrame) -> list[str]:
    """Kolumny przebiegu bez kolumn dodanych w analizie (te zmieniają się w przebiegu)."""
    return [c for c in run_columns(raw) if c not in ("group", "ds", *CALIB_COLS)]


# --------------------------------------------------------------------------------------
# metryki jakości
# --------------------------------------------------------------------------------------
def confusion(y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Macierz pomyłek (wiersze: klasa prawdziwa, kolumny: przewidziana); etykiety spoza
    labels nie mogą wystąpić."""
    k = len(labels)
    t = np.searchsorted(labels, y_true)
    p = np.searchsorted(labels, y_pred)
    return np.bincount(t * k + p, minlength=k * k).reshape(k, k)


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def average_precision_hard(C: np.ndarray) -> np.ndarray:
    """AP dla każdej klasy z twardych predykcji (wynik 1 dla przewidzianej klasy, 0 dla
    pozostałych): R * P + (1 - R) * częstość, jak sklearn.average_precision_score dla
    takich wyników. Klasy bez próbek w y_true dostają NaN."""
    n = C.sum()
    support = C.sum(axis=1)
    tp = np.diag(C)
    recall = _ratio(tp, support)
    precision = _ratio(tp, C.sum(axis=0))
    ap = recall * precision + (1 - recall) * support / n
    return np.where(support > 0, ap, np.nan)


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """AP = suma (R_k - R_(k-1)) * P_k po progach równych kolejnym różnym wynikom, jak
    sklearn.metrics.average_precision_score; NaN, gdy w y nie ma próbek pozytywnych."""
    y = np.asarray(y, dtype=bool)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-np.asarray(score, dtype=float), kind="mergesort")
    s, y = np.asarray(score)[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]   # ostatnia próbka każdego progu
    tps = np.cumsum(y)[last]
    precision = tps / (last + 1)
    recall = tps / n_pos
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def proba_average_precision(y_true: np.ndarray, P: np.ndarray, classes: np.ndarray,
                            labels: np.ndarray, positive: int | None) -> float:
    """AP z rozkładu głosów P (n, l; kolumny w kolejności classes). Binarna: dla klasy
    pozytywnej labels[positive]; wieloklasowa: średnia makro po klasach obecnych w y_true
    (jeden kontra reszta)."""
    col = {c: j for j, c in enumerate(np.asarray(classes).tolist())}

    def score(c: object) -> np.ndarray:
        j = col.get(c)
        return P[:, j] if j is not None else np.zeros(len(P))

    if positive is not None:
        c = labels[positive].item()
        return average_precision(y_true == c, score(c))
    present = np.unique(y_true)
    return float(np.mean([average_precision(y_true == c, score(c.item())) for c in present]))


def classification_quality(C: np.ndarray, positive: int | None) -> dict[str, float]:
    """Metryki z macierzy pomyłek. positive = indeks klasy pozytywnej (binarna: klasa
    mniejszościowa) albo None (wieloklasowa: średnie makro po klasach z y_true lub z
    predykcji, jak sklearn z zero_division=0; balanced accuracy i AP po klasach z y_true)."""
    support = C.sum(axis=1)
    predicted = C.sum(axis=0)
    tp = np.diag(C)
    recall = _ratio(tp, support)
    precision = _ratio(tp, predicted)
    f1 = _ratio(2 * precision * recall, precision + recall)
    ap = average_precision_hard(C)
    present = support > 0
    out = {"accuracy": tp.sum() / C.sum(),
           "balanced_accuracy": recall[present].mean()}
    if positive is None:
        seen = present | (predicted > 0)
        out.update(precision=precision[seen].mean(), recall=recall[seen].mean(),
                   f1=f1[seen].mean(), avg_precision=np.nanmean(ap))
    else:
        out.update(precision=precision[positive], recall=recall[positive],
                   f1=f1[positive], avg_precision=ap[positive])
    return out


def regression_quality(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    ss_tot = ((y_true - np.mean(y_true)) ** 2).sum()
    mse = float(np.mean(err ** 2))
    return {"mse": mse, "mae": float(np.mean(np.abs(err))),
            "r2": 1 - (err ** 2).sum() / ss_tot if ss_tot > 0 else np.nan}


def agreement(y: np.ndarray, y_ref: np.ndarray, task: str, eps: float,
              atol: float = 0.0) -> np.ndarray:
    """Maska zgodności z predykcją odniesienia. Klasyfikacja: ta sama klasa. Regresja:
    |y - y_ref| <= eps * |y_ref| + atol (błąd względny w tolerancji eps; atol chroni
    predykcje bliskie zera, domyślnie 0)."""
    if task == "regression":
        y, y_ref = np.asarray(y, dtype=float), np.asarray(y_ref, dtype=float)
        return np.abs(y - y_ref) <= eps * np.abs(y_ref) + atol
    return np.asarray(y) == np.asarray(y_ref)


# --------------------------------------------------------------------------------------
# tabela metryk: wiersz na (przebieg, scenariusz, metoda)
# --------------------------------------------------------------------------------------
def class_info(raw: pd.DataFrame) -> dict[str, tuple[np.ndarray, int | None]]:
    """Dla każdego zbioru klasyfikacyjnego: (etykiety, indeks klasy pozytywnej); klasa
    pozytywna w binarnej = najrzadsza w y_true po wszystkich seedach, w wieloklasowej None."""
    info = {}
    cls = raw[(raw["group"] != "regression") & (raw["mode"] == "batch")]
    for ds, g in cls.groupby("ds", sort=False):
        first = g.drop_duplicates([c for c in ("seed", "fold") if c in g])
        y = np.concatenate(first["y_true"].to_list())
        labels = np.unique(np.concatenate([y, *g["y_pred"].to_list()]))
        positive = None
        if g["group"].iloc[0] == "binary":
            present, counts = np.unique(y, return_counts=True)
            positive = int(np.searchsorted(labels, present[counts.argmin()]))
        info[ds] = (labels, positive)
    return info


def run_metrics(raw: pd.DataFrame, eps: float = 0.01, atol: float = 0.0) -> pd.DataFrame:
    """Metryki WF-05 i WF-06 dla każdego wiersza pliku wyników.

    Kolumny: klucz (group, ds, dataset, seed, mode, method, family, pi, T), jakość według
    zadania, agree_full / agree_rf (zgodność z full_voting albo full_averaging i z
    rf_sklearn), n, n_agree, b / c (próbki, na których rację ma tylko metoda / tylko pełny
    zespół: dane do McNemara), koszt. Gdy przy val_size > 0 są dwa lasy (forest_data),
    metody porównuje się z odniesieniem z ich lasu, a w tabeli zostaje jeden wiersz
    odniesienia (las "train")."""
    info = class_info(raw)
    run_cols = _run_cols(raw)
    family = families(raw)
    rows = []
    for _, g in raw.groupby([*run_cols, "mode"], sort=False, dropna=False):
        task = g["task"].iloc[0]
        group, ds = g["group"].iloc[0], g["ds"].iloc[0]
        names = g["method"].tolist()
        if len(set(names)) != len(names):
            raise ValueError(f"run_metrics: method twice in one run of {ds} (seed "
                             f"{g['seed'].iloc[0]}, fold {g['fold'].iloc[0] if 'fold' in g else 0})"
                             f"; filter runs with other settings first")
        y_true = np.asarray(g["y_true"].iloc[0])
        preds = dict(zip(names, map(np.asarray, g["y_pred"])))
        times = dict(zip(names, g["time_s"].astype(float)))
        full = full_ref(task)
        y_full = preds.get(full)
        ok_full = None if y_full is None or task == "regression" else y_full == y_true
        for (i, r), name in zip(g.iterrows(), names):
            y, used = preds[name], np.asarray(r["n_used"])
            row = {"group": group, "ds": ds, "dataset": r["dataset"], "seed": r["seed"],
                   "folds": int(r.get("folds", 0)), "fold": int(r.get("fold", 0)),
                   "test_size": r.get("test_size"),
                   "mode": r["mode"], "method": name, "family": family.loc[i],
                   "pi": r.get("pi"), "T": int(r["T"]), "n": len(y),
                   "forest_data": r.get("forest_data", "train")}
            if task == "regression":
                row.update(regression_quality(y_true, y))
            else:
                labels, positive = info[ds]
                row.update(classification_quality(confusion(y_true, y, labels), positive))
                row["avg_precision_hard"] = row["avg_precision"]
                P = proba_matrix(r)
                if P is not None:
                    row["avg_precision"] = proba_average_precision(
                        y_true, P, np.asarray(r["proba_classes"]), labels, positive)
                row["ap_source"] = "votes" if P is not None else "hard"
            for key, ref in (("full", full), ("rf", REF_RF)):
                if ref in preds:
                    a = agreement(y, preds[ref], task, eps, atol)
                    row[f"agree_{key}"] = a.mean()
                    if key == "full":
                        row["n_agree"] = int(a.sum())
                        if task != "regression":
                            row["agree_full_minclass"] = minclass_agreement(a, preds[ref])
                    row[f"speedup_vs_{key}"] = times[ref] / times[name]
            delta = r.get("delta")
            if task == "regression" and y_full is not None and pd.notna(delta):
                # zgodność w tolerancji bezwzględnej delta samej metody (to, co gwarantuje
                # kryterium zatrzymania), obok zgodności w błędzie względnym eps
                within = np.abs(y - y_full) <= delta
                row["agree_delta"] = float(within.mean())
                row["n_agree_delta"] = int(within.sum())    # do testu gwarancji pi
            if ok_full is not None:
                ok = y == y_true
                row["b"] = int((ok & ~ok_full).sum())
                row["c"] = int((~ok & ok_full).sum())
            row.update(time_s=times[name], ms_per_sample=times[name] / len(y) * 1e3,
                       trees_mean=used.mean(), trees_min=int(used.min()),
                       trees_frac=used.mean() / int(r["T"]))
            for c in CALIB_COLS:
                if c in r.index:
                    row[c] = r[c]
            rows.append(row)
    m = pd.DataFrame(rows)
    # przy dwóch lasach odniesienia są w obu; zostaje las uczony na całej części uczącej
    if m["forest_data"].nunique() > 1:
        dup = m.duplicated(["ds", "seed", "fold", "mode", "method"], keep=False)
        m = m[~dup | (m["forest_data"] == "train")]
    return m.reset_index(drop=True)


def method_order(m: pd.DataFrame) -> list[str]:
    """Odniesienia najpierw, potem metody w kolejności z pliku."""
    names = list(dict.fromkeys(m["method"]))
    return [x for x in REFS if x in names] + [x for x in names if x not in REFS]


PASS_KEY = ["group", "ds", "dataset", "seed", "mode", "method"]
PASS_SUMS = ["n", "n_agree", "n_agree_delta", "b", "c"]


def passes(m: pd.DataFrame) -> pd.DataFrame:
    """Przejścia: wiersz na (zbiór, seed, scenariusz, metoda) z liczbami zsumowanymi po
    foldach (n, n_agree, b, c, jeśli są). Przy walidacji krzyżowej przejście obejmuje każdą
    próbkę zbioru dokładnie raz, więc testy na poziomie próbek (McNemar, test gwarancji pi)
    nie liczą tej samej próbki kilka razy; przy podziale train/test przejście = przebieg.
    agree_full = n_agree / n, folds_used = liczba foldów w przejściu."""
    sums = [c for c in PASS_SUMS if c in m]
    g = m.groupby(PASS_KEY, sort=False, dropna=False)
    out = g[sums].sum(min_count=1)                  # brak we wszystkich foldach -> brak
    out["pi"] = g["pi"].first()
    out["folds_used"] = g.size()
    if "n_agree" in out:
        out["agree_full"] = out["n_agree"] / out["n"]
    return out.reset_index()


# --------------------------------------------------------------------------------------
# kalibracja progów na części walidacyjnej
# --------------------------------------------------------------------------------------
def split_mask(n: int, seed: int, dataset: str, val_frac: float, fold: int = 0) -> np.ndarray:
    """Maska części walidacyjnej (True) wśród n próbek testowych; deterministyczna dla
    (seed, zbiór, fold), wspólna dla wszystkich metod przebiegu. Fold 0 (także jedyny podział
    train/test) daje tę samą maskę co przed walidacją krzyżową."""
    key = [int(seed), zlib.crc32(dataset.encode())] + ([int(fold)] if fold else [])
    rng = np.random.default_rng(key)
    mask = np.zeros(n, dtype=bool)
    mask[rng.permutation(n)[:int(round(val_frac * n))]] = True
    return mask


def calibrate(raw: pd.DataFrame, target: float, eps: float = 0.01, atol: float = 0.0,
              val_frac: float = 0.5) -> pd.DataFrame:
    """Kalibracja progów metod progowych do wymaganej zgodności target (warunek WF-07).

    Rodzina metody to ta sama metoda (typ i parametry) dla różnych pi albo k
    (tradeoff.families; w plikach bez kolumny params według nazwy, tradeoff.method_family).
    W każdym przebiegu próbki testowe dzielą się losowo na część walidacyjną (val_frac)
    i ewaluacyjną. Na części walidacyjnej (scenariusz batch) dla każdej rodziny wybierany
    jest najtańszy (najmniej drzew) próg o zgodności z pełnym zespołem >= target; gdy żaden
    nie osiąga target, próg o największej zgodności (calib_status = "unreached").

    Wynik ma format pliku wyników (wejście run_metrics): wiersz na (przebieg, scenariusz,
    rodzina albo metoda bez progu), tablice tylko z części ewaluacyjnej, time_s
    przeskalowane do jej liczby próbek (przyspieszenie się nie zmienia). Rodzina dostaje
    nazwę "<rodzina>@<target>", kolumny calib_member (wybrana metoda), calib_status
    i calib_val_agree. Scenariusz online (pierwsze n_online próbek) używa progu wybranego
    w batch i próbek ewaluacyjnych spośród nich."""
    if not 0 < val_frac < 1:
        raise ValueError(f"calibrate: val_frac must be in (0, 1), got {val_frac}")
    run_cols = _run_cols(raw)
    family = families(raw)
    out = []
    for _, run in raw.groupby(run_cols, sort=False, dropna=False):
        batch = run[run["mode"] == "batch"]
        if batch.empty:
            raise ValueError("calibrate: needs the batch mode for every run")
        task = run["task"].iloc[0]
        full = full_ref(task)
        y_true = np.asarray(batch["y_true"].iloc[0])
        val = split_mask(len(y_true), run["seed"].iloc[0], str(run["dataset"].iloc[0]),
                         val_frac, int(run["fold"].iloc[0]) if "fold" in run else 0)
        preds = dict(zip(batch["method"], map(np.asarray, batch["y_pred"])))
        used = dict(zip(batch["method"], map(np.asarray, batch["n_used"])))
        if full not in preds:
            raise ValueError(f"calibrate: {full} missing in a run of {run['ds'].iloc[0]}")
        choice: dict[str, tuple[str, str, float]] = {}      # metoda -> (nazwa, status, agree)
        members_of: dict[str, list[str]] = {}
        batch_family = dict(zip(batch["method"], family.loc[batch.index]))
        for name in preds:
            fam = batch_family[name]
            if fam is None or name in REFS:
                choice[name] = (name, "reference" if name in REFS else "no threshold",
                                np.nan)
            else:
                members_of.setdefault(fam, []).append(name)
        for fam, members in members_of.items():
            agree = {x: agreement(preds[x][val], preds[full][val], task, eps, atol).mean()
                     for x in members}
            cost = {x: used[x][val].mean() for x in members}
            ok = [x for x in members if agree[x] >= target]
            if ok:
                best, status = min(ok, key=lambda x: (cost[x], -agree[x])), "reached"
            else:
                best, status = max(members, key=lambda x: (agree[x], -cost[x])), "unreached"
            choice[best] = (f"{fam}@{target:g}", status, agree[best])
        for _, r in run.iterrows():
            if r["method"] not in choice:
                continue
            name, status, val_agree = choice[r["method"]]
            n = len(r["y_true"])
            keep = ~val[:n]
            row = r.to_dict()
            for c in [*ARRAY_COLS, *INDEX_COLS]:
                if c in ARRAY_COLS or isinstance(r.get(c), np.ndarray):
                    row[c] = np.asarray(r[c])[keep]
            P = proba_matrix(r)
            if P is not None:
                row["y_proba"] = P[keep].ravel()
            row["time_s"] = r["time_s"] * keep.sum() / n
            row["calib_member"] = r["method"]
            row["method"] = name
            row["calib_status"] = status
            row["calib_val_agree"] = val_agree
            out.append(row)
    return pd.DataFrame(out).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# agregacja: mediana i rozrzut
# --------------------------------------------------------------------------------------
def iqr(s: pd.Series) -> float:
    return float(s.quantile(0.75) - s.quantile(0.25)) if s.notna().any() else np.nan


def spread(m: pd.DataFrame, cols: Sequence[str], by: Sequence[str]) -> pd.DataFrame:
    """Mediana, IQR, std, min i max kolumn cols w grupach by (kolumny wielopoziomowe:
    metryka, statystyka)."""
    cols = [c for c in cols if c in m.columns and m[c].notna().any()]
    return m.groupby(list(by), sort=False)[cols].agg(["median", iqr, "std", "min", "max"])


def per_dataset(m: pd.DataFrame, value: str, stat: str = "median") -> pd.DataFrame:
    """Tabela zbiór x metoda wartości value po seedach (domyślnie mediana)."""
    return (m.groupby(["ds", "method"], sort=False)[value].agg(stat).unstack("method")
            .reindex(columns=[x for x in method_order(m) if x in set(m["method"])]))


def overhead(m: pd.DataFrame) -> pd.DataFrame:
    """NF-03: czas pełnego zespołu we własnej implementacji (full_voting / full_averaging,
    wszystkie drzewa) względem rf.predict (rf_sklearn) per przebieg, wiersz na
    (grupa, scenariusz) z medianą, min, max i liczbą przebiegów powyżej 1,2x."""
    if "speedup_vs_rf" not in m:
        return pd.DataFrame()
    full = m[m["method"].isin((REF_FULL, REF_FULL_REG)) & m["speedup_vs_rf"].notna()]
    if full.empty:
        return pd.DataFrame()
    ratio = (1 / full["speedup_vs_rf"]).rename("time_full / time_rf")
    g = ratio.groupby([full["group"], full["mode"]], sort=False)
    return pd.DataFrame({"runs": g.size(), "median": g.median(), "min": g.min(),
                         "max": g.max(), "runs > 1.2": g.apply(lambda s: int((s > 1.2).sum())),
                         "NF-03 met (median <= 1.2)": g.median() <= 1.2})
