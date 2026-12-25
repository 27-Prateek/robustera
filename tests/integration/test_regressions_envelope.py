"""Regression tests for envelope probing, multiple gates and the reference perturbation scale."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy.special import expit

from robustera import StressTest
from robustera.adapters import CallableAdapter
from robustera.core.data import EvalData, TabularSchema
from robustera.scenarios import ScenarioSpec, StepSpec, apply_scenario

pytestmark = pytest.mark.filterwarnings("ignore")


def _sign_model() -> CallableAdapter:
    return CallableAdapter(
        lambda X: (np.asarray(X, float)[:, 0] > 0).astype(int),
        task="classification",
        classes=[0, 1],
    )


def _data(seed: int, n: int = 4000, sd0: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    X = np.random.default_rng(seed).standard_normal((n, 2))
    X[:, 0] *= sd0
    return X, (X[:, 0] > 0).astype(int)


def _noise(hi: float) -> list[dict]:
    return [
        {
            "operator": "gaussian_noise",
            "params": {"scale": [0.0, hi]},
            "config": {"features": ["x0"], "bound": "none"},
        }
    ]


# ------------------------------------------------------------------ envelope
def test_failure_at_envelope_corner_inside_wider_space_fails() -> None:
    """Space [0, 0.6], envelope [0, 0.4]: the corner's true accuracy is 0.879 < 0.90.
    Before the fix, 39 of 67 runs said `pass`. The corner is now always evaluated and
    locked."""
    fails = 0
    for seed in range(4):
        Xs, ys = _data(1000 + seed)
        Xh, yh = _data(500000 + seed)
        res = StressTest(_sign_model(), scenarios=_noise(0.6)).run(
            Xs,
            ys,
            confirm=(Xh, yh),
            metric="accuracy",
            threshold=0.9,
            budget=30,
            seed=seed,
            envelope={"gaussian_noise.scale": [0.0, 0.4]},
        )
        sources = [e["source"] for e in res.confirmation["scenarios"]]
        assert "envelope_corner" in sources
        assert any(r.phase == "envelope_corner" for r in res.records)
        fails += res.decision == "fail"
    assert fails >= 3


def test_safe_envelope_inside_failing_space_passes() -> None:
    Xs, ys = _data(1001)
    Xh, yh = _data(500001)
    res = StressTest(_sign_model(), scenarios=_noise(0.6)).run(
        Xs,
        ys,
        confirm=(Xh, yh),
        metric="accuracy",
        threshold=0.9,
        budget=30,
        seed=1,
        envelope={"gaussian_noise.scale": [0.0, 0.25]},  # true corner accuracy 0.922
    )
    assert res.decision == "pass"
    assert res.confirmation["n_confirmed"] >= 1  # failures outside are still found


def test_unexamined_envelope_is_inconclusive() -> None:
    Xs, ys = _data(1002)
    Xh, yh = _data(500002)
    res = StressTest(_sign_model(), scenarios=_noise(0.6)).run(
        Xs,
        ys,
        confirm=(Xh, yh),
        metric="accuracy",
        threshold=0.9,
        budget={"max_evaluations": 6, "confirmation_evaluations": 1},
        seed=2,
        envelope={"gaussian_noise.scale": [0.0, 0.25]},
    )
    assert res.decision == "inconclusive"
    assert any("not tested on the holdout" in r or "not examined" in r for r in res.reasons)


# ------------------------------------------------------------------ multiple gates
def test_two_gates_are_tested_separately() -> None:
    """Each gate gets its own one-sided test; the member's p-value is Bonferroni over gates."""
    Xs, ys = _data(1003)

    def proba(X: np.ndarray) -> np.ndarray:
        p = expit(3.0 / (1 + np.asarray(X, float)[:, 1] ** 2))
        return np.c_[1 - p, p]

    m = CallableAdapter(
        lambda X: (np.asarray(X, float)[:, 0] > 0).astype(int),
        predict_proba_fn=proba,
        task="classification",
        classes=[0, 1],
        label_mode="predict",
    )
    Xh, yh = _data(500003)
    res = StressTest(m, scenarios=_noise(1.0)).run(
        Xs,
        ys,
        confirm=(Xh, yh),
        gates=[
            {"metric": "accuracy", "threshold": 0.9, "scale": 0.1},
            {"metric": "mean_confidence", "threshold": 0.5, "scale": 0.1},
        ],
        budget=30,
        seed=3,
        envelope={"gaussian_noise.scale": [0.0, 1.0]},
    )
    tested = [e for e in res.confirmation["scenarios"] if not e.get("untested")]
    assert tested
    assert all("Bonferroni over 2 gates" in e.get("note", "") for e in tested)
    assert res.decision == "fail"  # accuracy truly fails at the corner (0.75)


# ------------------------------------------------------------------ perturbation scale
def _added_noise_sd(train: np.ndarray, target: np.ndarray, s: float) -> float:
    sch = TabularSchema.infer(EvalData.build(train).X)
    d = EvalData.build(target)
    spec = ScenarioSpec(
        steps=(StepSpec(operator="gaussian_noise", config={"bound": "none"}, params={"scale": s}),),
        seed=0,
    )
    out, _ = apply_scenario(spec, d, sch)
    return float(np.std(np.asarray(out.X["x0"], float) - target[:, 0]))


def test_holdout_noise_uses_search_split_scale() -> None:
    """Reverting the reference-scale fix makes this fail (a mutant without it passed
    every earlier test)."""
    search = np.random.default_rng(0).standard_normal((4000, 1))
    holdout = 2.0 * np.random.default_rng(1).standard_normal((4000, 1))
    added = _added_noise_sd(search, holdout, 0.5)
    assert added == pytest.approx(0.5 * search.std(), rel=0.05)  # not 0.5 * 2


def test_confirmation_accuracy_matches_truth_on_wider_holdout() -> None:
    Xs, ys = _data(1004)
    Xh, yh = _data(500004, sd0=2.0)
    res = StressTest(_sign_model(), scenarios=_noise(1.0)).run(
        Xs,
        ys,
        confirm=(Xh, yh),
        metric="accuracy",
        threshold=0.9,
        budget=30,
        seed=4,
        envelope={"gaussian_noise.scale": [0.0, 1.0]},
    )
    sd_ref = float(Xs[:, 0].std())
    for e in res.confirmation["scenarios"]:
        s = e["values"]["gaussian_noise.scale"]
        truth = 1 - math.atan(s * sd_ref / 2.0) / math.pi
        se = math.sqrt(truth * (1 - truth) / len(yh))
        assert abs(e["metrics"]["accuracy"] - truth) < 4.5 * se + 1e-9, (s, e["metrics"], truth)


def test_constant_feature_gets_same_absolute_noise_on_every_split() -> None:
    search = np.zeros((500, 1))
    holdout = np.full((500, 1), 3.0) + 0.01 * np.random.default_rng(2).standard_normal((500, 1))
    a = _added_noise_sd(search, search, 0.5)
    b = _added_noise_sd(search, holdout, 0.5)
    assert a == pytest.approx(0.5, rel=0.1) and b == pytest.approx(0.5, rel=0.1)


def test_clip_never_moves_values_inside_the_splits_own_range() -> None:
    search = np.random.default_rng(3).uniform(0, 1, (2000, 1))
    holdout = np.random.default_rng(4).uniform(-1, 2, (2000, 1))  # wider than search bounds
    sch = TabularSchema.infer(EvalData.build(search).X)
    spec = ScenarioSpec(
        steps=(StepSpec(operator="gaussian_noise", params={"scale": 1e-9}),), seed=0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out, _ = apply_scenario(spec, EvalData.build(holdout), sch)
    moved = np.abs(np.asarray(out.X["x0"], float) - holdout[:, 0]) > 1e-6
    assert moved.sum() == 0  # before the fix: every holdout value outside [0, 1] moved
