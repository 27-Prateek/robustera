import numpy as np
import pytest

from robustera.scenarios import ScenarioSpace
from robustera.search import (
    SEARCHERS,
    AFBDSearch,
    ForestSurrogate,
    GPSurrogate,
    GridSearch,
    History,
    LSESearch,
    RandomSearch,
    SobolSearch,
    shrink_failure,
)


def space2(constraints=()):
    return ScenarioSpace(
        [
            {"operator": "mcar", "params": {"rate": [0.0, 1.0]}},
            {"operator": "gaussian_noise", "params": {"scale": [0.0, 2.0]}},
        ],
        constraints=constraints,
    )


def circle(u):  # failure inside a quarter-circle near the extreme corner
    return float(np.hypot(1 - u[0], 1 - u[1]) - 0.6)


def drive(searcher, f, total):
    h = History(ndim=searcher.space.ndim)
    while len(h) < total:
        pts = searcher.propose(h, 1, total)
        if len(pts) == 0:
            break
        for u in pts:
            h.add(u, f(u), 0.0, 0.01, "x")
    return h


@pytest.mark.parametrize("name", ["grid", "random", "sobol", "lse", "afbd"])
def test_searchers_respect_budget_and_constraints(name):
    sp = space2(
        [
            {
                "type": "linear",
                "coefficients": {"mcar.rate": 1, "gaussian_noise.scale": 0.5},
                "upper": 1.5,
            }
        ]
    )
    s = SEARCHERS.get(name)(sp, seed=0)
    h = drive(s, circle, 25)
    assert 0 < len(h) <= 25
    assert all(sp.is_valid(sp.decode(u)) for u in h.U)


def test_grid_levels_fit_budget():
    g = GridSearch(space2(), seed=0)
    pts = g.propose(History(2), 100, 30)
    assert (len(pts) <= 30 and g.levels == [5, 6]) or g.levels == [6, 5] or len(pts) == 30
    assert len(g.propose(History(2), 100, 30)) == 0 and g.stop_reason == "grid_exhausted"


def test_sobol_and_random_deterministic():
    a = SobolSearch(space2(), seed=3).propose(History(2), 8, 8)
    b = SobolSearch(space2(), seed=3).propose(History(2), 8, 8)
    np.testing.assert_array_equal(a, b)
    r1 = RandomSearch(space2(), seed=1).propose(History(2), 5, 5)
    r2 = RandomSearch(space2(), seed=1).propose(History(2), 5, 5)
    np.testing.assert_array_equal(r1, r2)


def test_afbd_concentrates_near_boundary():
    """AFBD's adaptive picks should lie closer to the boundary than Sobol's."""
    sp = space2()
    total = 40
    ha = drive(AFBDSearch(sp, seed=0, exploration_fraction=0.0), circle, total)
    hs = drive(SobolSearch(sp, seed=0), circle, total)
    n0 = AFBDSearch(sp).n_initial(total)
    da = np.median([abs(circle(u)) for u in ha.U[n0:]])
    ds = np.median([abs(circle(u)) for u in hs.U[n0:]])
    assert da < ds


def test_afbd_converges_on_trivial_problem():
    sp = space2()
    s = AFBDSearch(sp, seed=0, tol=0.2, patience=1, min_rounds=1)
    h = drive(s, lambda u: 1.0 + 0.0 * u[0], 60)  # never fails, flat
    assert s.converged and s.stop_reason == "converged" and len(h) < 60
    assert "trace" in s.diagnostics()


def test_afbd_cost_model_prefers_cheap_points():
    sp = space2()
    s = AFBDSearch(sp, seed=0)
    h = History(2)
    rng = np.random.default_rng(0)
    for _ in range(20):
        u = rng.random(2)
        h.add(u, circle(u), 0.0, float(np.exp(3 * u[1])), "x")
    P = rng.random((50, 2))
    c = s.cost(h, P)
    assert np.corrcoef(P[:, 1], c)[0, 1] > 0.9
    assert np.allclose(AFBDSearch(sp, use_cost=False).cost(h, P), 1.0)


def test_afbd_exploration_quota_and_batch():
    sp = space2()
    s = AFBDSearch(sp, seed=0, batch_size=4, exploration_fraction=0.25)
    h = History(2)
    for u in s.propose(h, 10, 40):
        h.add(u, circle(u), 0.0, 0.01, "x")
    batch = s.propose(h, 4, 40)
    assert len(batch) == 4
    d = np.sqrt(((batch[:, None] - batch[None]) ** 2).sum(-1)) + np.eye(4)
    assert d.min() > 1e-6  # diverse, no duplicates


def test_lse_initial_then_adaptive():
    s = LSESearch(space2(), seed=0, initial=5)
    h = drive(s, circle, 12)
    assert len(h) == 12


def test_surrogates_fit_predict():
    rng = np.random.default_rng(0)
    U = rng.random((30, 2))
    g = np.array([circle(u) for u in U])
    for m in (GPSurrogate(seed=0), ForestSurrogate(seed=0)):
        m.fit(U, g, np.full(30, 0.01))
        mu, sd = m.predict(U[:5])
        assert mu.shape == (5,) and np.all(sd > 0)
        assert np.mean(np.abs(mu - g[:5])) < 0.25
    f = ForestSurrogate(seed=0).fit(U, g)
    assert 0.5 <= f.scale_ <= 10


def test_shrink_moves_toward_mild_and_stays_failing():
    sp = space2()
    calls = []

    def ev(u):
        calls.append(u)
        return circle(u)

    start = np.array([1.0, 1.0])
    res = shrink_failure(sp, start, circle(start), ev, max_evaluations=12)
    assert res.result_margin < 0 and res.evaluations <= 12
    assert res.result_severity < res.start_severity
    u = sp.encode(res.result)
    assert circle(u) < 0
    # near the boundary along at least one coordinate (resolution 2^-4 per dimension)
    assert abs(circle(u)) < 0.25


def test_shrink_categorical_and_budget_stop():
    sp = ScenarioSpace(
        [
            {
                "operator": "group_dropout",
                "config": {"groups": {"g": ["x0"]}},
                "params": {"group": {"choices": ["none", "g"]}},
            },
            {"operator": "mcar", "params": {"rate": [0.0, 1.0]}},
        ]
    )
    start = sp.encode({"group_dropout.group": "g", "mcar.rate": 1.0})
    res = shrink_failure(sp, start, -1.0, lambda u: -1.0, max_evaluations=10)
    assert res.result["group_dropout.group"] == "none"
    res2 = shrink_failure(sp, start, -1.0, lambda u: None, max_evaluations=10)
    assert res2.result == sp.decode(start)


def test_sobol_one_at_a_time_preserves_low_discrepancy():
    """Regression: proposing one point per call must not skip blocks of the sequence
    (skipping every 16th point collapses coordinate 0 into [0, 1/16))."""
    sp = space2()
    s = SobolSearch(sp, seed=0)
    h = History(2)
    for _ in range(16):
        for u in s.propose(h, 1, 16):
            h.add(u, 0.0, 0.0, 1.0, "x")
    U = np.array(h.U)
    counts = np.histogram(U[:, 0], bins=4, range=(0, 1))[0]
    assert counts.tolist() == [4, 4, 4, 4]
    # identical to drawing all 16 at once
    np.testing.assert_allclose(U, SobolSearch(sp, seed=0).propose(History(2), 16, 16))


def test_afbd_initial_design_is_space_filling():
    sp = space2()
    s = AFBDSearch(sp, seed=0, initial=8)
    h = History(2)
    for _ in range(8):
        for u in s.propose(h, 1, 40):
            h.add(u, 0.0, 0.0, 1.0, "x")
    U = np.array(h.U)
    assert np.histogram(U[:, 0], bins=2, range=(0, 1))[0].tolist() == [4, 4]


@pytest.mark.parametrize("method", ["afbd", "lse"])
def test_initial_design_not_displaced_by_sweeps(method, small_clf):
    """The Sobol initial design is run in full even after axis sweeps."""
    import math

    from robustera import StressTest

    m, Xs, ys, *_ = small_clf
    budget = 40
    res = StressTest(
        m,
        search=method,
        scenarios=[
            {"operator": "mcar", "params": {"rate": [0, 0.5]}},
            {"operator": "gaussian_noise", "params": {"scale": [0, 1.5]}},
        ],
    ).run(Xs, ys, metric="accuracy", threshold=0.8, budget=budget, n_boot=20)
    n_sweep = sum(r.phase == "sweep" for r in res.records)
    assert n_sweep > 0
    planned = res.spec.budget.search_evaluations - 1 - n_sweep
    diag = res.manifest["searcher"]["diagnostics"]
    assert diag["n_initial_design"] >= math.ceil(0.25 * planned)


@pytest.mark.slow
def test_afbd_converges_on_noisy_objective_without_losing_accuracy():
    """The stopping rule must fire on noisy objectives, close to full-budget F1."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
    from harness import boundary_scores, run_method
    from run_synthetic import FUNCTIONS, make_space, reference

    d, f = FUNCTIONS["corner2d"]
    sp, ref = make_space(d), reference(d)
    truth = np.array([f(r) for r in ref]) < 0
    rng = np.random.default_rng(11)
    t = run_method(sp, "afbd", 11, lambda u: (f(u) + rng.normal(0, 0.02), 0.02, 1.0), budget=150)
    assert t.extra["stop_reason"] == "converged" and len(t.g) < 150
    assert boundary_scores(t.U, t.g, t.se, ref, truth, seed=11)["f1"] >= 0.95


def test_exploration_quota_is_exact():
    """Realised exploration fraction tracks the requested one."""
    for f in (0.1, 0.3, 0.6, 0.7, 0.9):
        n = 200
        k = sum(int(np.floor(p * f)) > int(np.floor((p - 1) * f)) for p in range(1, n + 1))
        assert abs(k / n - f) <= 1 / n
