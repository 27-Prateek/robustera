"""Subgroup CIs, corrected tests, explicit missing level, holdout confirmation."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from robustera import StressTest
from robustera.metrics.registry import MetricContext
from robustera.metrics.subgroup import MISSING, locked_subgroups, subgroup_metrics

try:
    import pandas as pd
except ImportError:  # pandas is optional: the minimal-install CI job runs without it
    pd = None

requires_pandas = pytest.mark.skipif(pd is None, reason="needs pandas")


def _ctx(y, yp):
    return MetricContext(
        task="classification", y=np.asarray(y), y_pred=np.asarray(yp), classes=np.array([0, 1])
    )


def test_ci_tests_and_missing_level():
    rng = np.random.default_rng(0)
    n = 600
    g = np.array(["a"] * 300 + ["b"] * 250 + [None] * 50, dtype=object)
    y = rng.integers(0, 2, n)
    yp = y.copy()
    bad = np.flatnonzero(g == "b")
    yp[bad[:100]] = 1 - yp[bad[:100]]  # group b: accuracy 0.6
    out = subgroup_metrics("accuracy", _ctx(y, yp), {"g": g}, 30, threshold=0.8, n_boot=400)
    rows = {r["level"]: r for r in out["subgroups"]}
    assert set(rows) == {"a", "b", MISSING}  # missing values are a level, not dropped
    assert rows[MISSING]["support"] == 50
    b = rows["b"]
    assert b["lower"] <= b["value"] <= b["upper"] and b["margin"] < 0
    assert b["significant_failure"] and not rows["a"]["significant_failure"]
    assert out["family_size"] == 3 and all("p_adjusted" in r for r in rows.values())
    assert locked_subgroups(out) == [("g", "b")]
    assert "exploratory" in out["worst"]["note"]


@requires_pandas
def test_subgroups_are_confirmed_on_holdout():
    rng = np.random.default_rng(1)
    n = 2400
    X = rng.normal(size=(n, 4))
    grp = rng.choice(["x", "y"], n)
    y = (X[:, 0] + 0.2 * rng.normal(size=n) > 0).astype(int)
    flip = (grp == "y") & (rng.random(n) < 0.35)  # labels in group y are noisy
    y[flip] = 1 - y[flip]
    df = pd.DataFrame(X, columns=list("abcd"))
    df["grp"] = grp
    m = LogisticRegression().fit(X[:800], y[:800])

    class M:  # model that ignores the group column
        classes_ = m.classes_

        def predict(self, Z):
            return m.predict(np.asarray(Z[list("abcd")], dtype=float))

        def predict_proba(self, Z):
            return m.predict_proba(np.asarray(Z[list("abcd")], dtype=float))

    r = StressTest(
        M(),
        task="classification",
        scenarios=[
            {
                "operator": "gaussian_noise",
                "params": {"scale": [0, 0.3]},
                "config": {"features": list("abcd")},
            }
        ],
    ).run(
        df.iloc[800:1600],
        y[800:1600],
        confirm=(df.iloc[1600:], y[1600:]),
        groups=["grp"],
        metric="accuracy",
        threshold=0.8,
        budget=6,
        n_boot=50,
        sweep_points=0,
        categorical=["grp"],
    )
    sg = r.subgroups
    assert ["grp", "y"] in sg["locked"]
    conf = {x["level"]: x for x in sg["confirm"]["subgroups"]}
    assert set(conf) == {"y"} and conf["y"]["significant_failure"]


def test_confirmation_family_is_fixed_at_lock():
    """Locked levels without support, or absent, stay in the family."""
    y = np.ones(200, int)
    yp = np.r_[np.zeros(15, int), np.ones(185, int)]
    g = np.array(["x"] * 20 + ["y"] * 180)
    out = subgroup_metrics(
        "accuracy",
        _ctx(y, yp),
        {"g": g},
        30,
        threshold=0.9,
        only=[("g", "x"), ("g", "y")],
        n_boot=200,
    )
    assert out["family_size"] == 2
    x = next(r for r in out["subgroups"] if r["level"] == "x")
    assert x["untested"] and not x["significant_failure"]
    out = subgroup_metrics(
        "accuracy",
        _ctx(y, yp),
        {"g": np.array(["y"] * 200)},
        30,
        threshold=0.9,
        only=[("g", "x"), ("g", "y")],
        n_boot=200,
    )
    assert out["family_size"] == 2 and {r["level"] for r in out["subgroups"]} == {"x", "y"}
