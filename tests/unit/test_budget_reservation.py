"""Regression tests: the time cap must not crash a run, and the confirmation reserve holds."""

import time

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import robustera.core.evaluator as evaluator_mod
from robustera import Budget, StressTest
from robustera.core.budget import BudgetTracker
from robustera.core.errors import InvalidRunSpecError

SPACE = [{"operator": "gaussian_noise", "params": {"scale": [0.0, 2.0]}}]


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=1500, n_features=6, random_state=0)
    m = LogisticRegression(max_iter=1000).fit(X[:500], y[:500])
    return m, X[500:1000], y[500:1000], X[1000:], y[1000:]


def test_time_cap_expiring_mid_evaluation_does_not_crash(data, monkeypatch):
    m, Xs, ys, Xc, yc = data
    real = evaluator_mod.apply_scenario

    def slow(*a, **k):
        time.sleep(0.15)
        return real(*a, **k)

    monkeypatch.setattr(evaluator_mod, "apply_scenario", slow)
    res = StressTest(m, scenarios=SPACE, search="random").run(
        Xs,
        ys,
        confirm=(Xc, yc),
        metric="accuracy",
        threshold=0.5,
        budget=Budget(max_evaluations=1000, max_seconds=0.5, confirmation_evaluations=3),
        n_boot=20,
        sweep_points=0,
    )
    assert res.manifest["budget"]["stop_reason"] == "max_seconds"
    # the reserved confirmation still ran after the time cap stopped the search
    assert res.manifest["budget"]["confirm_evaluations"] >= 1
    assert res.decision in ("pass", "fail")


def test_confirmation_predictions_are_reserved(data):
    m, Xs, ys, Xc, yc = data
    # random search never converges, so only the prediction cap can stop it
    res = StressTest(m, scenarios=SPACE, search="random").run(
        Xs,
        ys,
        confirm=(Xc, yc),
        metric="accuracy",
        threshold=0.5,
        budget=Budget(max_evaluations=40, max_predictions=10_000, confirmation_evaluations=4),
        n_boot=20,
        sweep_points=0,
    )
    b = res.manifest["budget"]
    assert b["stop_reason"] == "max_predictions"
    assert b["confirm_evaluations"] >= 1  # confirmation was not starved
    assert b["predictions"] <= 10_000
    assert res.decision != "invalid"


def test_unfittable_reservation_fails_early(data):
    m, Xs, ys, Xc, yc = data
    with pytest.raises(InvalidRunSpecError, match="confirmation reservation"):
        StressTest(m, scenarios=SPACE).run(
            Xs,
            ys,
            confirm=(Xc, yc),
            metric="accuracy",
            threshold=0.5,
            budget=Budget(max_evaluations=40, max_predictions=1000, confirmation_evaluations=4),
        )


def test_try_charge_is_atomic_and_refundable():
    t = BudgetTracker(Budget(max_evaluations=2))
    assert t.try_charge(10) and t.try_charge(10)
    assert not t.try_charge(10) and t.stop_reason == "max_evaluations"
    t.refund(10)
    assert t.evaluations == 1 and t.predictions == 10
    assert np.isclose(t.snapshot()["predictions"], 10)
