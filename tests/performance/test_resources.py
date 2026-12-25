"""Performance and resource tests. Run with ``-m perf``."""

import time

import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier

from robustera import Budget, StressTest

pytestmark = pytest.mark.perf


@pytest.fixture(scope="module")
def big():
    X, y = make_classification(n_samples=22_000, n_features=20, n_informative=8, random_state=0)
    m = HistGradientBoostingClassifier(max_iter=60, random_state=0).fit(X[:2000], y[:2000])
    return m, X[2000:12000], y[2000:12000], X[12000:], y[12000:]


def test_prediction_budget_is_hard(big):
    m, Xs, ys, *_ = big
    res = StressTest(m, scenarios=[{"operator": "mcar", "params": {"rate": [0, 0.8]}}]).run(
        Xs,
        ys,
        metric="accuracy",
        threshold=0.8,
        budget=Budget(max_evaluations=1000, max_predictions=55_000),
        n_boot=30,
    )
    assert res.manifest["budget"]["predictions"] <= 55_000
    assert res.manifest["budget"]["stop_reason"] == "max_predictions"


def test_time_budget(big):
    m, Xs, ys, *_ = big
    t = time.perf_counter()
    # random search never declares convergence, so only the time cap can stop this run
    # (AFBD may legitimately converge first on a 1-D space on a fast machine)
    res = StressTest(
        m, search="random", scenarios=[{"operator": "mcar", "params": {"rate": [0, 0.8]}}]
    ).run(
        Xs,
        ys,
        metric="accuracy",
        threshold=0.8,
        budget=Budget(max_evaluations=10_000, max_seconds=5.0),
        n_boot=30,
    )
    elapsed = time.perf_counter() - t
    assert res.manifest["budget"]["stop_reason"] == "max_seconds"
    # one evaluation may overrun the cap; allow a generous margin for slow CI machines
    assert elapsed < 5.0 + 20.0


def test_10k_rows_incremental_memory(big):
    """Measure (not assume) incremental peak traced memory for a 10k-row demo run."""
    import tracemalloc

    m, Xs, ys, Xc, yc = big
    tracemalloc.start()
    StressTest(m).run(
        Xs, ys, confirm=(Xc, yc), metric="accuracy", threshold=0.8, budget=30, n_boot=100
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak / 2**20 < 2048, f"peak traced memory {peak / 2**20:.0f} MiB"
