"""Regression tests for the release gate: clean-model misses, splits with groups, overlap
detection, untestable gates, tampered reports, shift budgets and stop reasons."""

import warnings

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from robustera import StressTest
from robustera.testing import RobustnessAssertionError, assert_robust


def test_assert_robust_fails_when_confirmation_baseline_fails():
    """Holdout on which the clean model misses the gate."""
    X, y = make_classification(3000, 5, random_state=0, flip_y=0.0, class_sep=2.0)
    m = LogisticRegression().fit(X[:1000], y[:1000])
    rng = np.random.default_rng(1)
    yc = y[2000:].copy()
    flip = rng.random(1000) < 0.25
    yc[flip] = 1 - yc[flip]
    sc = [{"operator": "gaussian_noise", "params": {"scale": [0, 0.05]}}]
    with pytest.raises(RobustnessAssertionError, match="release decision is 'fail'") as ei:
        assert_robust(
            m,
            X[1000:2000],
            y[1000:2000],
            metric="accuracy",
            threshold=0.85,
            scenarios=sc,
            budget=20,
            confirm=(X[2000:], yc),
        )
    assert ei.value.result.exit_code == 1


def test_assert_robust_agrees_with_decision_in_default_split_mode():
    """Near-threshold model, default split; never pass on a non-pass run."""
    warnings.filterwarnings("ignore")
    X, y = make_classification(2400, 5, random_state=0, flip_y=0.15)
    m = LogisticRegression().fit(X[:800], y[:800])
    acc = (m.predict(X[800:]) == y[800:]).mean()
    sc = [{"operator": "gaussian_noise", "params": {"scale": [0, 0.02]}}]
    for seed in range(20):
        try:
            res = assert_robust(
                m,
                X[800:],
                y[800:],
                metric="accuracy",
                threshold=round(acc, 2),
                scenarios=sc,
                budget=12,
                seed=seed,
            )
        except RobustnessAssertionError:
            continue
        assert res.decision == "pass", (seed, res.reasons)


def test_assert_robust_split_carries_groups_and_clusters():
    """Per-row groups/clusters are split with the rows; clusters stay whole."""
    X, y = make_classification(1200, 4, random_state=0, class_sep=2.0)
    m = LogisticRegression().fit(X[:400], y[:400])
    Xe, ye = X[400:], y[400:]
    g = np.where(Xe[:, 0] > 0, "hi", "lo")
    cl = np.arange(len(ye)) // 8
    res = assert_robust(
        m,
        Xe,
        ye,
        metric="accuracy",
        threshold=0.5,
        budget=6,
        n_boot=30,
        scenarios=[{"operator": "gaussian_noise", "params": {"scale": [0, 0.1]}}],
        groups={"g": g},
        clusters=cl,
    )
    assert res.decision == "pass"
    assert res.manifest["bootstrap_unit"] == "cluster"
    assert res.subgroups["search"]["subgroups"]


def test_low_cardinality_disjoint_holdout_is_accepted():
    """Four ternary features (81 distinct rows), disjoint split -> no refusal,
    no warning, and the overlap is recorded."""
    from robustera.core.errors import RobusteraWarning

    rng = np.random.default_rng(0)
    X = rng.integers(0, 3, size=(3000, 4)).astype(float)
    y = (X.sum(1) + rng.normal(0, 1, 3000) > 4).astype(int)
    m = LogisticRegression().fit(X[:1000], y[:1000])
    sc = [{"operator": "gaussian_noise", "params": {"scale": [0, 0.5]}}]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RobusteraWarning)
        r = StressTest(m, scenarios=sc).run(
            X[1000:2000],
            y[1000:2000],
            confirm=(X[2000:], y[2000:]),
            metric="accuracy",
            threshold=0.5,
            budget=4,
            n_boot=20,
            sweep_points=0,
        )
    ov = r.manifest["data"]["confirm"]["row_overlap_with_search"]
    assert ov["in_search"] > 0.9 and ov["leak"] < 0.02 + 2 * ov["leak_se_null"]
    res = assert_robust(
        m,
        X[1000:],
        y[1000:],
        metric="accuracy",
        threshold=0.5,
        budget=4,
        n_boot=20,
        sweep_points=0,
        scenarios=sc,
    )
    assert res.decision == "pass"


def test_unavailable_bootstrap_is_untested_not_confirmed():
    """AUROC gate on a 60-row holdout with ~2 positives -> no test possible."""
    warnings.filterwarnings("ignore")
    X, y = make_classification(4000, 6, weights=[0.96, 0.04], flip_y=0.02, random_state=3)
    m = LogisticRegression().fit(X[:2000], y[:2000])
    r = StressTest(
        m, scenarios=[{"operator": "gaussian_noise", "params": {"scale": [0, 3.0]}}]
    ).run(
        X[2000:3000],
        y[2000:3000],
        confirm=(X[3000:3060], y[3000:3060]),
        metric="auroc",
        threshold=0.9,
        budget=20,
        n_boot=100,
        seed=0,
        envelope={"gaussian_noise.scale": [0, 3.0]},
    )
    fam = r.confirmation["scenarios"]
    assert fam and all(e["untested"] and e["p_value"] is None for e in fam)
    assert not any(e["confirmed"] for e in fam)
    assert r.confirmation["n_untested"] == len(fam)
    # the only failure reason allowed is the (point-estimate) clean-baseline gate
    assert not any("confirmed failure" in x for x in r.reasons)


def test_replay_rejects_failures_relabelled_invalid(tmp_path):
    """Relabel failing records 'invalid', empty the family, claim 'pass'."""
    import hashlib
    import json

    from robustera import Budget, replay

    X, y = make_classification(
        3000, 5, n_informative=5, n_redundant=0, class_sep=2.0, random_state=0
    )
    m = LogisticRegression().fit(X[:1000], y[:1000])
    sc = [{"operator": "gaussian_noise", "params": {"scale": [0, 3.0]}}]
    r = StressTest(m, scenarios=sc).run(
        X[1000:2000],
        y[1000:2000],
        confirm=(X[2000:], y[2000:]),
        metric="accuracy",
        threshold=0.85,
        budget=Budget(max_evaluations=16, confirmation_evaluations=5),
        n_boot=50,
        envelope={"gaussian_noise.scale": [0, 3.0]},
    )
    assert r.decision == "fail"
    d = r.save(tmp_path / "b")
    data = dict(search=(X[1000:2000], y[1000:2000]), confirm=(X[2000:], y[2000:]))
    assert replay(d, m, **data).ok
    doc = json.loads((d / "report.json").read_text(encoding="utf-8"))
    for rec in doc["records"]:
        if rec["phase"] != "baseline" and (
            rec["status"] in ("error", "fail") or (rec["margin"] is not None and rec["margin"] < 0)
        ):
            rec["status"] = "invalid"
    c = doc["confirmation"]
    c["scenarios"], c["family_size"] = [], 0
    c["lock_hash"] = hashlib.sha256(json.dumps([], sort_keys=True).encode()).hexdigest()
    doc["decision"] = "pass"
    (d / "report.json").write_text(json.dumps(doc), encoding="utf-8")
    (d / "records.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in doc["records"]), encoding="utf-8"
    )
    rep = replay(d, m, **data)
    assert not rep.ok
    assert rep.mismatches  # relabelled records re-evaluate as failures, not invalid
    assert any(x["what"] in ("decision", "confirmation.family") for x in rep.conclusion_mismatches)


def test_max_predictions_covers_shifts_and_is_hard():
    """A natural-shift dataset that does not fit is skipped, not overspent."""
    from robustera import Budget
    from robustera.adapters import wrap_model
    from robustera.core.data import EvalData
    from robustera.core.runner import run_stress
    from robustera.core.runspec import RunSpec
    from robustera.reporting.html import render_html

    X, y = make_classification(3000, 5, random_state=0)
    m = LogisticRegression().fit(X[:500], y[:500])
    spec = RunSpec(
        task="classification",
        gates=[{"metric": "accuracy", "threshold": 0.7}],
        space={"steps": [{"operator": "gaussian_noise", "params": {"scale": [0, 1]}}]},
        budget=Budget(max_evaluations=10, max_predictions=6000, confirmation_evaluations=2),
        n_boot=50,
    )
    s = EvalData.build(X[500:1000], y[500:1000])
    c = EvalData.build(X[1000:1500], y[1000:1500])
    sh = {"site_b": EvalData.build(X[1500:3000], y[1500:3000])}
    r = run_stress(wrap_model(m, task="classification"), spec, s, c, shifts=sh)
    assert r.manifest["budget"]["predictions"] <= 6000
    assert r.shifts["site_b"]["status"] == "skipped"
    assert "site_b" in render_html(r)


def test_stop_reason_recorded_when_search_budget_is_spent():
    """A search that spends its evaluations says so."""
    X, y = make_classification(1500, 5, random_state=0)
    m = LogisticRegression().fit(X[:500], y[:500])
    r = StressTest(
        m,
        search="random",
        scenarios=[{"operator": "gaussian_noise", "params": {"scale": [0, 1.0]}}],
    ).run(X[500:], y[500:], metric="accuracy", threshold=0.6, budget=8, n_boot=20, shrink_targets=0)
    assert r.manifest["searcher"]["stop_reason"] == "search_budget"
    assert r.manifest["budget"]["stop_reason"] == "max_evaluations"
