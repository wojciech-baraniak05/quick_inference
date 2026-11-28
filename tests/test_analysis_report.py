"""Testy analizy z analysis/: metryki WF-05 / WF-06 (evaluation.py), kalibracja progów,
testy statystyczne WF-07 (stat_tests.py) i zapis raportu (report.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

import evaluation as ev  # noqa: E402
import report  # noqa: E402
import stat_tests as st  # noqa: E402


# --------------------------------------------------------------------------------------
# metryki
# --------------------------------------------------------------------------------------
def test_binary_quality_matches_sklearn_for_positive_class():
    rng = np.random.default_rng(0)
    y = rng.choice([3, 7], size=400, p=[0.8, 0.2])
    p = np.where(rng.random(400) < 0.85, y, 10 - y)
    labels = np.array([3, 7])
    q = ev.classification_quality(ev.confusion(y, p, labels), positive=1)
    assert q["accuracy"] == pytest.approx(accuracy_score(y, p))
    assert q["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, p))
    assert q["precision"] == pytest.approx(precision_score(y, p, pos_label=7))
    assert q["recall"] == pytest.approx(recall_score(y, p, pos_label=7))
    assert q["f1"] == pytest.approx(f1_score(y, p, pos_label=7))
    assert q["avg_precision"] == pytest.approx(average_precision_score(y == 7, p == 7))


def test_multiclass_quality_is_macro_like_sklearn():
    rng = np.random.default_rng(1)
    labels = np.array([0, 2, 5, 9])
    y = rng.choice(labels, size=600, p=[0.5, 0.3, 0.15, 0.05])
    p = np.where(rng.random(600) < 0.7, y, rng.choice(labels, size=600))
    q = ev.classification_quality(ev.confusion(y, p, labels), positive=None)
    kw = {"average": "macro", "zero_division": 0}
    assert q["accuracy"] == pytest.approx(accuracy_score(y, p))
    assert q["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, p))
    assert q["precision"] == pytest.approx(precision_score(y, p, **kw))
    assert q["recall"] == pytest.approx(recall_score(y, p, **kw))
    assert q["f1"] == pytest.approx(f1_score(y, p, **kw))
    onehot = lambda v: (v[:, None] == labels[None, :]).astype(float)  # noqa: E731
    assert q["avg_precision"] == pytest.approx(
        average_precision_score(onehot(y), onehot(p), average="macro"))


def test_class_never_predicted_gives_ap_equal_to_prevalence():
    labels = np.array([0, 1])
    C = ev.confusion(np.array([0, 0, 0, 1]), np.array([0, 0, 0, 0]), labels)
    assert ev.average_precision_hard(C)[1] == pytest.approx(0.25)


def test_regression_quality_and_relative_agreement():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.1, 1.9, 3.3, 4.0])
    q = ev.regression_quality(y, p)
    assert q["mse"] == pytest.approx(mean_squared_error(y, p))
    assert q["mae"] == pytest.approx(mean_absolute_error(y, p))
    assert q["r2"] == pytest.approx(r2_score(y, p))
    ref = np.array([1.0, 2.0, 3.0, 0.0])
    a = ev.agreement(np.array([1.01, 2.05, 3.0, 0.001]), ref, "regression", eps=0.02)
    assert a.tolist() == [True, False, True, False]
    assert ev.agreement(np.array([0.001]), np.array([0.0]), "regression", 0.02, atol=0.01)[0]


# --------------------------------------------------------------------------------------
# testy statystyczne
# --------------------------------------------------------------------------------------
def test_holm_adjusts_in_order_and_keeps_nan():
    out = st.holm(np.array([0.01, 0.04, np.nan, 0.03]))
    assert out[[0, 1, 3]] == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(out[2])


def test_mcnemar_exact_p():
    assert st.mcnemar(5, 5)[1] == pytest.approx(1.0)
    assert st.mcnemar(0, 0) == (0.0, 1.0)
    stat, p = st.mcnemar(10, 0)
    assert p == pytest.approx(2 / 2 ** 10)
    assert stat == pytest.approx(81 / 10)


def test_friedman_matches_scipy_with_ties():
    rng = np.random.default_rng(2)
    piv = pd.DataFrame(rng.integers(0, 4, size=(12, 5)).astype(float),
                       columns=list("abcde"))
    res = st.friedman(piv)
    ref = stats.friedmanchisquare(*piv.to_numpy().T)
    assert res["statistic"] == pytest.approx(ref.statistic)
    assert res["p"] == pytest.approx(ref.pvalue)


def test_friedman_all_ties_and_nemenyi_at_critical_difference():
    tied = pd.DataFrame(np.ones((4, 3)), columns=list("abc"))
    assert st.friedman(tied)["p"] == 1.0
    k, n, alpha = 4, 10, 0.05
    cd = st.critical_difference(k, n, alpha)
    ranks = pd.Series({"a": 1.0, "b": 1.0 + cd, "c": 3.0, "d": 4.0})
    nem = st.nemenyi(ranks, n, alpha)
    p = nem.loc[(nem["method_a"] == "a") & (nem["method_b"] == "b"), "p"].item()
    assert p == pytest.approx(alpha, rel=1e-3)


def test_friedman_nemenyi_ranks_best_first():
    piv = pd.DataFrame({"fast": np.arange(20) + 10.0, "mid": np.arange(20) + 5.0,
                        "slow": np.arange(20) + 1.0})
    res, ranks, nem = st.friedman_nemenyi(piv, 0.05, higher_better=True)
    assert ranks.index.tolist() == ["fast", "mid", "slow"]
    assert res["reject_H0"]
    assert nem.loc[nem["method_b"] == "slow", "better"].tolist() == ["fast", "mid"]


def test_wilcoxon_pairs_holm_and_direction():
    piv = pd.DataFrame({"a": np.linspace(2, 3, 10), "b": np.linspace(1, 2, 10) + 1e-3,
                        "c": np.linspace(1, 2, 10)})
    w = st.wilcoxon_pairs(piv, 0.05, higher_better=True, log=True).set_index(
        ["method_a", "method_b"])
    assert w.loc[("a", "b"), "reject_H0"]
    assert w.loc[("a", "b"), "better"] == "a"
    assert w.loc[("a", "b"), "effect"] > 1
    assert w["p_holm"].ge(w["p"]).all()
    lower = st.wilcoxon_pairs(piv, 0.05, higher_better=False)
    assert lower.loc[0, "better"] == "b"


# --------------------------------------------------------------------------------------
# tabela wyników: metryki przebiegów, kalibracja, raport
# --------------------------------------------------------------------------------------
def fake_results(datasets=("d1", "d2", "d3"), seeds=(1, 2), n=200, n_online=50,
                 task="classification") -> pd.DataFrame:
    """Plik wyników z trzema rodzinami: X (pi90 tani i niezgodny, pi98 drogi i zgodny),
    Y (jeden próg) i metodą bez progu Z; full_voting / full_averaging to odniesienie."""
    full = ev.full_ref(task)
    rows = []
    for d_i, ds in enumerate(datasets):
        for seed in seeds:
            rng = np.random.default_rng([d_i, seed])
            if task == "regression":
                y_true = rng.normal(10, 2, n)
                y_full = y_true + rng.normal(0, 0.5, n)
                off = lambda frac: y_full * (1 + 0.05 * (rng.random(n) < frac))  # noqa: E731
            else:
                y_true = rng.integers(0, 2, n)
                y_full = np.where(rng.random(n) < 0.9, y_true, 1 - y_true)
                off = lambda frac: np.where(rng.random(n) < frac, 1 - y_full, y_full)  # noqa
            preds = {full: (y_full, 101, 1.0), "X_pi90": (off(0.2), 10, 0.1),
                     "X_pi98": (off(0.005), 40, 0.4), "Y_pi95": (off(0.01), 30, 0.3),
                     "Z": (off(0.05), 20, 0.2)}
            for mode in ("batch", "online"):
                k = n if mode == "batch" else n_online
                for name, (y, trees, t) in preds.items():
                    rows.append({"dataset": ds, "seed": seed, "task": task, "n_trees": 101,
                                 "T": 101, "l": 2 if task != "regression" else 0,
                                 "n_test": n, "n_online": n_online, "mode": mode,
                                 "method": name, "pi": np.nan, "delta": np.nan,
                                 "time_s": t * k / n * (1 + 0.1 * seed),
                                 "y_true": y_true[:k], "y_pred": y[:k],
                                 "n_used": np.full(k, trees)})
    raw = pd.DataFrame(rows)
    raw["group"] = np.where(raw["task"] == "regression", "regression", "binary")
    raw["ds"] = raw["dataset"]
    return raw


def test_run_metrics_classification_columns_and_reference():
    m = ev.run_metrics(fake_results())
    full = m[(m["method"] == "full_voting")]
    assert (full["agree_full"] == 1).all() and (full["speedup_vs_full"] == 1).all()
    assert {"balanced_accuracy", "avg_precision", "b", "c", "trees_frac"} <= set(m.columns)
    x = m[(m["method"] == "X_pi90") & (m["mode"] == "batch")]
    assert np.allclose(x["speedup_vs_full"], 10.0)
    assert np.allclose(x["trees_frac"], 10 / 101)
    assert (x["n"] - x["n_agree"] >= x["b"] + x["c"]).all()
    assert (x["trees_min"] == 10).all()
    # najgorsza klasa pełnego lasu nie ma wyższej zgodności niż średnia
    assert (x["agree_full_minclass"] <= x["agree_full"] + 1e-12).all()
    assert (full["agree_full_minclass"] == 1).all()


def test_minclass_agreement():
    agree = np.array([True, True, False, True, False])
    y_ref = np.array([0, 0, 0, 1, 1])
    assert ev.minclass_agreement(agree, y_ref) == 0.5          # klasa 1: 1 z 2


def test_calibrate_picks_cheapest_threshold_reaching_target():
    raw = fake_results()
    cal = ev.calibrate(raw, target=0.98, val_frac=0.5)
    batch = cal[cal["mode"] == "batch"]
    assert set(batch["method"]) == {"full_voting", "X@0.98", "Y@0.98", "Z"}
    x = batch[batch["method"] == "X@0.98"]
    assert (x["calib_member"] == "X_pi98").all() and (x["calib_status"] == "reached").all()
    assert (batch[batch["method"] == "Z"]["calib_status"] == "no threshold").all()
    # tablice z części ewaluacyjnej, wspólnej dla metod przebiegu, i czas przeskalowany
    first = batch[(batch["dataset"] == "d1") & (batch["seed"] == 1)]
    assert first["y_true"].map(len).nunique() == 1
    assert len(first["y_true"].iloc[0]) == 100
    online = cal[(cal["mode"] == "online") & (cal["method"] == "full_voting")]
    assert online["y_true"].map(len).max() < 50
    unreached = ev.calibrate(raw, target=1.5)
    y = unreached[(unreached["mode"] == "batch") & (unreached["method"] == "X@1.5")]
    assert (y["calib_status"] == "unreached").all()
    assert (y["calib_member"] == "X_pi98").all()        # najbardziej zgodny próg
    m = ev.run_metrics(cal)
    assert m.groupby(["ds", "seed", "mode"])["method"].nunique().eq(4).all()


def test_regression_metrics_relative_eps_and_delta():
    raw = fake_results(task="regression")
    raw.loc[raw["method"] != "full_averaging", "delta"] = 1e9
    m = ev.run_metrics(raw, eps=0.01)
    x = m[(m["method"] == "X_pi90") & (m["mode"] == "batch")]
    assert (x["agree_full"] < 0.9).all() and (x["agree_delta"] == 1).all()
    assert {"mse", "mae", "r2"} <= set(m.columns) and "b" not in m.columns


def test_report_writes_summary_and_test_tables(tmp_path):
    files = []
    for task in ("classification", "regression"):
        path = tmp_path / f"{task}.parquet"
        fake_results(task=task).drop(columns=["group", "ds"]).to_parquet(path)
        files.append(path)
    out = tmp_path / "report"
    report.main(files, out, alpha=0.05, target=0.98, plots=False)
    for name in ["report.md", "summary_binary.csv", "summary_binary.tex",
                 "summary_regression.md", "tests_classification.csv", "tests_regression.tex",
                 "mcnemar_classification.csv", "wilcoxon_regression.csv",
                 "friedman_classification.csv", "nemenyi_regression.csv",
                 "calibration_classification.csv", "metrics_runs.csv"]:
        assert (out / name).is_file(), name
    fr = pd.read_csv(out / "friedman_classification.csv")
    assert set(fr["metric"]) == {"speedup_vs_full (online)", "agree_full (batch)"}
    assert {"statistic", "p", "reject_H0", "cd"} <= set(fr.columns)
    tests = pd.read_csv(out / "tests_classification.csv", index_col="method")
    assert "X@0.98" in tests.index and "mcnemar_reject" in tests.columns
    assert "\\resizebox" in (out / "summary_binary.tex").read_text(encoding="utf-8")


def test_parse_args_validates_alpha_and_target():
    a = report.parse_args(["x.parquet", "--alpha", "0.01", "--target", "0.99"])
    assert a.alpha == 0.01 and a.target == 0.99 and a.files == ["x.parquet"]
    with pytest.raises(SystemExit):
        report.parse_args(["--alpha", "1.5"])
