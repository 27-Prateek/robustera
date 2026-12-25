import numpy as np
import pytest

from robustera.adapters import CallableAdapter, wrap_model
from robustera.core.budget import Budget, BudgetTracker
from robustera.core.data import EvalData, TabularSchema
from robustera.core.errors import BudgetExhausted, InvalidRunSpecError
from robustera.core.evaluator import Evaluator, Gate, combined_margin
from robustera.scenarios import ScenarioSpec, StepSpec


def test_budget_tracker_caps():
    t = BudgetTracker(Budget(max_evaluations=2, max_predictions=250))
    assert t.can_evaluate(100)
    t.charge(100)
    t.charge(100)
    assert not t.can_evaluate(10) and t.stop_reason == "max_evaluations"
    with pytest.raises(BudgetExhausted):
        t.charge(1)
    t2 = BudgetTracker(Budget(max_evaluations=10, max_predictions=150))
    t2.charge(100)
    assert not t2.can_evaluate(100) and t2.stop_reason == "max_predictions"
    t3 = BudgetTracker(Budget(max_evaluations=5, confirmation_evaluations=1))
    t3.charge(1, confirmation=True)
    assert not t3.can_evaluate(1, confirmation=True)
    with pytest.raises(ValueError):
        Budget(max_evaluations=5, shrink_evaluations=5)
    t4 = BudgetTracker(Budget(max_seconds=1e-9))
    assert not t4.can_evaluate(1) and t4.stop_reason == "max_seconds"
    assert t.snapshot()["evaluations"] == 2


def test_gate_margins():
    g = Gate(metric="accuracy", threshold=0.8)
    assert g.margin(0.9) == pytest.approx(0.1) and g.worst_margin() == pytest.approx(-0.8)
    h = Gate(metric="ece", threshold=0.1, scale=0.1)
    assert h.margin(0.15) == pytest.approx(-0.05)
    assert combined_margin([g, h], {"accuracy": 0.9, "ece": 0.15}) == pytest.approx(-0.5)
    with pytest.raises(Exception):
        Gate(metric="no_such_metric", threshold=1)


def _setup(small_clf):
    model, Xs, ys, *_ = small_clf
    d = EvalData.build(Xs, ys, name="search")
    s = TabularSchema.infer(d.X)
    ev = Evaluator(
        wrap_model(model),
        [Gate(metric="accuracy", threshold=0.7)],
        ["accuracy", "auroc"],
        schema=s,
        seed=0,
        n_boot=50,
    )
    return ev, d


def test_evaluator_record_and_cache(small_clf):
    ev, d = _setup(small_clf)
    t = BudgetTracker(Budget(max_evaluations=10))
    spec = ScenarioSpec(steps=(StepSpec(operator="mcar", params={"rate": 0.2}),), seed=0)
    r1 = ev.evaluate(spec, d, phase="search", tracker=t)
    assert r1.status in ("pass", "fail", "uncertain")
    assert r1.margin == pytest.approx(r1.metrics["accuracy"] - 0.7)
    assert r1.margin_lower <= r1.margin <= r1.margin_upper
    assert r1.predictions == d.n_rows and t.evaluations == 1
    r2 = ev.evaluate(spec, d, phase="search", tracker=t)
    assert r2.cached and t.evaluations == 1 and t.cache_hits == 1
    assert r2.metrics == r1.metrics


def test_evaluator_invalid_and_budget_skip(small_clf):
    ev, d = _setup(small_clf)
    t = BudgetTracker(Budget(max_evaluations=1))
    bad = ScenarioSpec(steps=(StepSpec(operator="mcar", params={"rate": 3.0}),))
    r = ev.evaluate(bad, d, phase="search", tracker=t)
    assert r.status == "invalid" and t.evaluations == 0  # invalid scenarios are not charged
    ev.evaluate(ScenarioSpec(), d, phase="baseline", tracker=t)
    r = ev.evaluate(ScenarioSpec(seed=9), d, phase="search", tracker=t)
    assert r.status == "skipped" and "budget" in r.error


def test_model_crash_is_a_failure_not_a_bug(small_clf):
    _, Xs, ys, *_ = small_clf

    def fragile(X):
        if np.isnan(X).any():
            raise ValueError("Input contains NaN")
        return (X[:, 0] > 0).astype(int)

    a = CallableAdapter(fragile, task="classification", classes=[0, 1])
    d = EvalData.build(Xs, ys)
    ev = Evaluator(a, [Gate(metric="accuracy", threshold=0.5)], ["accuracy"], n_boot=30)
    r = ev.evaluate(
        ScenarioSpec(steps=(StepSpec(operator="mcar", params={"rate": 0.3}),)), d, phase="search"
    )
    assert r.status == "error" and "NaN" in r.error and r.failed
    assert r.margin == pytest.approx(-0.5)  # worst accuracy 0 -> margin -threshold


def test_gates_require_labels_and_proba(small_clf):
    model, Xs, _ys, *_ = small_clf
    a = CallableAdapter(lambda X: (X[:, 0] > 0).astype(int), task="classification", classes=[0, 1])
    with pytest.raises(InvalidRunSpecError, match="predict_proba"):
        Evaluator(a, [Gate(metric="auroc", threshold=0.5)], [])
    with pytest.raises(InvalidRunSpecError, match="not a classification metric"):
        Evaluator(a, [Gate(metric="mae", threshold=0.5)], [])
    ev = Evaluator(wrap_model(model), [Gate(metric="accuracy", threshold=0.5)], [])
    with pytest.raises(InvalidRunSpecError, match="no labels"):
        ev.evaluate(ScenarioSpec(), EvalData.build(Xs), phase="x")
    with pytest.raises(InvalidRunSpecError):
        Evaluator(wrap_model(model), [], [])


def test_unlabelled_diagnostic_gate(small_clf):
    model, Xs, *_ = small_clf
    ev = Evaluator(
        wrap_model(model), [Gate(metric="mean_confidence", threshold=0.6)], [], n_boot=30
    )
    r = ev.evaluate(ScenarioSpec(), EvalData.build(Xs), phase="baseline")
    assert r.metrics["mean_confidence"] > 0 and "accuracy" not in r.metrics


def test_memory_tracking(small_clf):
    model, Xs, ys, *_ = small_clf
    ev = Evaluator(
        wrap_model(model),
        [Gate(metric="accuracy", threshold=0.5)],
        [],
        n_boot=20,
        track_memory=True,
    )
    r = ev.evaluate(ScenarioSpec(), EvalData.build(Xs, ys), phase="baseline")
    assert r.peak_memory_mb is not None and r.peak_memory_mb > 0
