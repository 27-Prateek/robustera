import numpy as np
import pytest

from robustera.core.errors import MetricUnavailable
from robustera.metrics.registry import MetricContext
from robustera.stats import (
    adjust,
    benjamini_hochberg,
    bootstrap_indices,
    bootstrap_statistic,
    holm,
    one_sided_pvalue,
    wilson_interval,
)
from robustera.stats.paired import paired_difference


def test_holm_known_values():
    p = [0.01, 0.04, 0.03, 0.005]
    # sorted: .005*4=.02, .01*3=.03, .03*2=.06, .04*1=.04 -> monotone: .02,.03,.06,.06
    np.testing.assert_allclose(holm(p), [0.03, 0.06, 0.06, 0.02])
    assert holm([]).size == 0


def test_bh_known_values():
    p = [0.01, 0.04, 0.03, 0.005]
    np.testing.assert_allclose(benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])
    np.testing.assert_allclose(adjust(p, "none"), p)
    with pytest.raises(ValueError):
        adjust(p, "bonf")


def test_bootstrap_indices_units(rng):
    clusters = np.repeat(np.arange(10), 3)
    for idx in bootstrap_indices(30, 20, rng, clusters=clusters):
        # whole clusters are drawn: counts per cluster are multiples of 3
        counts = np.bincount(clusters[idx], minlength=10)
        assert np.all(counts % 3 == 0)
    for idx in bootstrap_indices(50, 10, rng, block_size=5):
        assert len(idx) == 50
        assert np.all(np.diff(idx.reshape(10, 5), axis=1) == 1)
    with pytest.raises(ValueError):
        bootstrap_indices(0, 5, rng)


def test_bootstrap_coverage_of_mean():
    """Percentile CI for a mean should cover the truth ~95% of the time."""
    covered = 0
    trials = 200
    for t in range(trials):
        r = np.random.default_rng(t)
        x = r.normal(1.0, 1.0, 80)
        res = bootstrap_statistic(lambda i: float(x[i].mean()), 80, r, n_boot=300)
        covered += res.lower <= 1.0 <= res.upper
    assert 0.88 <= covered / trials <= 0.99


def test_bootstrap_failure_raises(rng):
    calls = {"n": 0}

    def stat(idx):
        calls["n"] += 1
        if calls["n"] > 1:  # full-sample estimate works, every replicate fails
            raise MetricUnavailable("undefined")
        return 1.0

    with pytest.raises(MetricUnavailable, match="valid replicates"):
        bootstrap_statistic(stat, 5, rng, n_boot=50)


def test_one_sided_pvalue():
    reps = np.linspace(-1, 1, 101)
    assert one_sided_pvalue(reps, 0.0, "less") == pytest.approx(
        52 / 102
    )  # 51 replicates >= 0, add-one
    assert one_sided_pvalue(np.full(99, -1.0), 0.0, "less") == pytest.approx(0.01)
    assert one_sided_pvalue(np.full(99, -1.0), 0.0, "greater") == pytest.approx(1.0)


def test_wilson():
    lo, hi = wilson_interval(5, 10)
    assert 0.23 < lo < 0.24 and 0.76 < hi < 0.77
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_paired_difference_uses_same_rows(rng):
    y = rng.integers(0, 2, 300)
    a = y.copy()
    a[:30] = 1 - a[:30]  # 90% accurate
    b = y.copy()
    b[:90] = 1 - b[:90]  # 70% accurate
    ca = MetricContext("classification", y, a, None, np.array([0, 1]))
    cb = MetricContext("classification", y, b, None, np.array([0, 1]))
    res = paired_difference("accuracy", ca, cb, rng, n_boot=500)
    assert res.estimate == pytest.approx(0.2)
    assert res.lower > 0.1 and res.p_two_sided < 0.01
    with pytest.raises(ValueError):
        paired_difference(
            "accuracy",
            ca,
            MetricContext("classification", y[:10], b[:10], None, np.array([0, 1])),
            rng,
        )
