"""Rozkład głosów odpytanych drzew (predict_proba_batch, predict_proba_one, w benchmarku
z głosów mierzonego wywołania predict_votes_*): zgodność z twardymi predykcjami, liczenie
poza pomiarem czasu, zapis w pliku wyników i average precision w analizie."""
import time

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from quick_inference.benchmark import (Benchmark, ForestMethods, proba_matrix, run_columns,
                                       store_runs)
from quick_inference.methods import (FullVoting, Glee, Hyper, IBPruning, MarginEarlyStop, MarginPi,
                                     MarginWorstCase, Own)
from quick_inference.methods.base import FixedVoting

import evaluation as ev


def methods_for(case):
    return [FullVoting(), IBPruning(pi=0.95, multiclass="pair"), Hyper(pi=0.95),
            Glee(pi=0.95), Glee(pi=0.95, order="fixed"),
            IBPruning(pi=0.95, multiclass="pair", order="shuffled", seed=3),
            MarginEarlyStop(k=0.0), MarginPi(pi=0.95), MarginWorstCase(pi=0.95),
            MarginWorstCase(rule="normal"), Own(pi=0.95, lam=0.5)]


@pytest.mark.parametrize("case_name", ["binary", "three"])
def test_proba_matches_hard_prediction_and_trees_used(case_name, request):
    case = request.getfixturevalue(case_name)
    for method in methods_for(case):
        method.fit(case.rf, case.X_train, case.y_train)
        if hasattr(method, "rng"):          # losowa kolejność: ten sam stan dla obu wywołań
            state = method.rng.bit_generator.state
        y, n_used = method.predict_batch(case.X_test)
        if hasattr(method, "rng"):
            method.rng.bit_generator.state = state
        P = method.predict_proba_batch(case.X_test)
        assert P.shape == (len(case.X_test), len(case.rf.classes_)), method.name
        np.testing.assert_allclose(P.sum(axis=1), 1.0)
        np.testing.assert_array_equal(case.rf.classes_[P.argmax(axis=1)], y)
        # ułamki głosów: P * n_used to całkowite liczby głosów odpytanych drzew
        votes = P * n_used[:, None]
        np.testing.assert_allclose(votes, np.round(votes), atol=1e-9)


@pytest.mark.parametrize("case_name", ["binary", "three"])
def test_proba_one_replays_predict_one(case_name, request):
    """Po odtworzeniu stanu generatora predict_proba_one pyta te same drzewa co predict_one
    (także przy losowej kolejności), a wynik jest taki jak predict_proba_batch dla metod
    bez losowania."""
    case = request.getfixturevalue(case_name)
    X = case.X_test[:40]
    for method in methods_for(case):
        method.fit(case.rf, case.X_train, case.y_train)
        rng = getattr(method, "rng", None)
        state = None if rng is None else rng.bit_generator.state
        hard = [method.predict_one(x[None, :]) for x in X]
        if rng is not None:
            rng.bit_generator.state = state
        P = np.stack([method.predict_proba_one(x[None, :]) for x in X])
        y, n_used = map(np.array, zip(*hard))
        np.testing.assert_array_equal(case.rf.classes_[P.argmax(axis=1)], y)
        votes = P * n_used[:, None]
        np.testing.assert_allclose(votes, np.round(votes), atol=1e-9, err_msg=method.name)
        if getattr(method, "order", "fixed") != "random":
            np.testing.assert_allclose(P, method.predict_proba_batch(X), err_msg=method.name)


def test_sklearn_rf_proba_is_predict_proba(binary):
    m = ForestMethods(binary.rf)
    P = m.run(binary.X_test, "batch", proba=True).proba
    np.testing.assert_allclose(P[m.index("rf_sklearn")],
                               binary.rf.predict_proba(binary.X_test), rtol=1e-6)
    P = m.run(binary.X_test[:10], "online", proba=True).proba
    np.testing.assert_allclose(P[m.index("rf_sklearn")],
                               binary.rf.predict_proba(binary.X_test[:10]), rtol=1e-6)


class SlowProba(FixedVoting):
    """Hard voting z bardzo wolnym liczeniem rozkładu z głosów: czas metody nie może go
    zawierać, a predict_proba_* (drugi przebieg) nie może być wołane."""

    name = "slow_proba"

    def proba_from_votes(self, votes, n_used):
        time.sleep(0.3)
        return super().proba_from_votes(votes, n_used)

    def predict_proba_batch(self, X):
        raise AssertionError("the benchmark must not run a second pass for the vote distribution")

    def predict_proba_one(self, x):
        raise AssertionError("the benchmark must not run a second pass for the vote distribution")


def test_proba_is_computed_outside_the_timed_run(binary):
    m = ForestMethods(binary.rf, methods=[FullVoting(), SlowProba()])
    res = m.run(binary.X_test, "batch", n_repeats=2, proba=True)
    assert res.times[1] < 0.15
    assert res.proba.shape == (2, len(binary.X_test), 2)
    res = m.run(binary.X_test[:10], "online", n_repeats=2, proba=True)
    assert res.times[1] < 0.15
    assert res.proba.shape == (2, 10, 2)


@pytest.mark.parametrize("mode", ["batch", "online"])
def test_benchmark_proba_equals_predict_proba(three, mode):
    """Rozkład z mierzonego wywołania (predict_votes_*) = predict_proba_* co do bitu, także
    dla rf_sklearn (soft voting) i GLEE z soft votingiem."""
    methods = methods_for(three)[1:] + [Glee(pi=0.95, order="fixed", voting="soft")]
    # domyślne metody ForestMethods (rf_sklearn, full_voting) + reszta methods_for
    m = ForestMethods(three.rf, X_train=three.X_train, y_train=three.y_train)
    for method in methods:
        m.add_method(method)
    X = three.X_test if mode == "batch" else three.X_test[:25]
    P = m.run(X, mode, proba=True).proba
    for i, method in enumerate(m.methods):
        if getattr(method, "order", "fixed") == "random":
            continue                            # kolejność zależy od stanu generatora
        if mode == "batch":
            ref = method.predict_proba_batch(X)
        else:
            ref = np.stack([method.predict_proba_one(x[None, :]) for x in X])
        np.testing.assert_array_equal(P[i], ref.astype(np.float32),
                                      err_msg=method.name)


@pytest.mark.parametrize("mode", ["batch", "online"])
def test_random_order_proba_uses_the_last_timed_permutations(three, mode):
    method = Glee(pi=0.9)                       # order="random": nowa permutacja co wywołanie
    m = ForestMethods(three.rf, methods=[FullVoting(), method])
    X = three.X_test if mode == "batch" else three.X_test[:30]
    Y, N, _, P = m.run(X, mode, n_repeats=3, proba=True)    # sprawdza też argmax
    P = P[1]
    np.testing.assert_allclose(P * N[1][:, None], np.round(P * N[1][:, None]), atol=1e-4)
    # stan generatora po przebiegu taki jak bez rozkładu głosów: rozkład nie losuje
    # (ForestMethods.run i tak cofa generator przed każdym pomiarem, reset_rng)
    ref = Glee(pi=0.9)
    ForestMethods(three.rf, methods=[FullVoting(), ref]).run(X, mode, 3)
    assert method.rng.bit_generator.state == ref.rng.bit_generator.state


def test_proba_only_for_classification(binary, regression):
    m = ForestMethods(binary.rf)
    assert m.run(binary.X_test[:10], "online", proba=True).proba.shape == (2, 10, 2)
    assert m.run(binary.X_test[:10], "online").proba is None
    assert ForestMethods(regression.rf).run(regression.X_test, "batch", proba=True).proba is None


def test_results_file_roundtrip_with_proba(tmp_path, three):
    m = ForestMethods(three.rf, methods=[FullVoting(), IBPruning(pi=0.95, multiclass="pair")])
    b = Benchmark(m, three.X_test, three.y_test, metadata={"dataset": "d", "seed": 1},
                  n_online=5).run(["batch", "online"])
    path = store_runs(tmp_path / "r.parquet", [b.to_frame()])
    raw = pd.read_parquet(path)
    assert "y_proba" not in run_columns(raw) and "proba_classes" not in run_columns(raw)
    batch = raw[raw["mode"] == "batch"].iloc[1]
    P = proba_matrix(batch)
    assert P.dtype == np.float32 and P.shape == (len(three.X_test), 3)
    np.testing.assert_array_equal(np.asarray(batch["proba_classes"])[P.argmax(axis=1)],
                                  batch["y_pred"])
    online = raw[raw["mode"] == "online"].iloc[1]
    P_online = proba_matrix(online)
    assert P_online.shape == (5, 3)
    np.testing.assert_array_equal(np.asarray(online["proba_classes"])[P_online.argmax(axis=1)],
                                  online["y_pred"])
    off = Benchmark(ForestMethods(three.rf), three.X_test, three.y_test, save_proba=False)
    assert "y_proba" not in off.run(["batch"]).to_frame()


# --------------------------------------------------------------------------------------
# analiza: average precision z rozkładu głosów
# --------------------------------------------------------------------------------------
def test_average_precision_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.3
    s = np.round(rng.random(500) * 0.6 + 0.4 * y, 1)    # dużo remisów
    assert ev.average_precision(y, s) == pytest.approx(average_precision_score(y, s))
    assert np.isnan(ev.average_precision(np.zeros(5, bool), np.ones(5)))


def test_run_metrics_uses_votes_for_average_precision(tmp_path, three):
    m = ForestMethods(three.rf, methods=[FullVoting(), IBPruning(pi=0.95, multiclass="pair")])
    b = Benchmark(m, three.X_test, three.y_test, metadata={"dataset": "d", "seed": 1},
                  n_online=5).run(["batch", "online"])
    path = store_runs(tmp_path / "r.parquet", [b.to_frame()])
    raw = ev.load_results([path])
    met = ev.run_metrics(raw)
    batch = met[met["mode"] == "batch"].set_index("method")
    assert (batch["ap_source"] == "votes").all()
    assert (met.loc[met["mode"] == "online", "ap_source"] == "votes").all()
    P = b.results["batch"].proba[0]
    onehot = (three.y_test[:, None] == three.rf.classes_[None, :])
    assert batch.loc["full_voting", "avg_precision"] == pytest.approx(
        average_precision_score(onehot, P, average="macro"))
    assert batch.loc["full_voting", "avg_precision"] != batch.loc["full_voting",
                                                                  "avg_precision_hard"]
    cal = ev.calibrate(raw, target=0.9)
    row = cal[(cal["mode"] == "batch")].iloc[0]
    assert proba_matrix(row).shape == (len(row["y_true"]), 3)
