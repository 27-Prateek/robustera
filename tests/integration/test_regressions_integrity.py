"""Regression tests: model errors, locking order, region bounds, family integrity,
checkpoint reuse, replay tampering, model crashes and near-duplicate holdouts."""

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from robustera import Budget, StressTest
from robustera.core.runner import _select_for_confirmation


def _linear(Z):  # propagates NaN, like many real models
    return np.asarray(Z, float) @ np.array([1.0, 2.0, 3.0])


@pytest.fixture(scope="module")
def reg_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 3))
    y = X @ np.array([1.0, 2.0, 3.0]) + rng.normal(0, 0.1, 600)
    return X, y


def test_errors_with_unbounded_metric_fail_inside_envelope(reg_data):
    """Model errors under an rmse gate (no finite worst value) must not pass."""
    X, y = reg_data
    r = StressTest(
        _linear, task="regression", scenarios=[{"operator": "mcar", "params": {"rate": [0, 0.5]}}]
    ).run(
        X[:300],
        y[:300],
        confirm=(X[300:], y[300:]),
        metric="rmse",
        threshold=0.5,
        budget=20,
        n_boot=30,
        envelope={"mcar.rate": [0, 0.5]},
    )
    assert r.decision == "fail" and r.exit_code == 1
    assert any("model raised errors" in s for s in r.reasons)
    assert r.atlas.n_errors > 0 and r.atlas.n_failed >= r.atlas.n_errors
    assert all("\n" not in s for s in r.reasons)


def test_errors_outside_envelope_are_reported_not_failing(reg_data):
    X, y = reg_data
    r = StressTest(
        _linear, task="regression", scenarios=[{"operator": "mcar", "params": {"rate": [0, 0.5]}}]
    ).run(
        X[:300],
        y[:300],
        metric="rmse",
        threshold=0.5,
        budget=12,
        n_boot=30,
        envelope={"mcar.rate": [0, 0]},
        sweep_points=0,
    )
    assert r.summary()["model_errors"] > 0
    assert not any("model raised errors" in s for s in r.reasons)


@pytest.fixture(scope="module")
def env_case():
    X, y = make_classification(
        4000, 5, n_informative=5, n_redundant=0, class_sep=2.0, random_state=0
    )
    m = LogisticRegression().fit(X[:1000], y[:1000])
    return m, X, y


@pytest.mark.parametrize("k", [1, 2, None])
def test_decision_independent_of_family_size(env_case, k):
    """In-envelope failures are locked first, so the decision cannot flip."""
    m, X, y = env_case
    sc = [
        {"operator": "gaussian_noise", "params": {"scale": [0, 3.0]}},
        {"operator": "mcar", "params": {"rate": [0, 0.9]}},
    ]
    env = {"gaussian_noise.scale": [0, 1.0], "mcar.rate": [0.3, 0.6]}
    r = StressTest(m, search="sobol", scenarios=sc).run(
        X[1000:2500],
        y[1000:2500],
        confirm=(X[2500:], y[2500:]),
        metric="accuracy",
        threshold=0.8,
        budget=Budget(max_evaluations=40, confirmation_evaluations=12),
        n_boot=50,
        envelope=env,
        confirm_options={"max_scenarios": k} if k else None,
    )
    assert r.decision == "fail"
    first = r.confirmation["scenarios"][0]["values"]
    assert first["gaussian_noise.scale"] <= 1.0 and 0.3 <= first["mcar.rate"] <= 0.6


def test_atlas_bounds_are_in_parameter_units(env_case):
    """Region bounds must lie inside each dimension's declared range."""
    m, X, y = env_case
    sc = [
        {"operator": "gaussian_noise", "params": {"scale": [0, 0.6]}},
        {"operator": "mcar", "params": {"rate": [0, 0.3]}},
    ]
    r = StressTest(m, scenarios=sc).run(
        X[1000:2000], y[1000:2000], metric="accuracy", threshold=0.95, budget=20, n_boot=30
    )
    assert r.atlas.regions
    for reg in r.atlas.regions:
        lo, hi = reg["bounds"]["gaussian_noise.scale"]
        assert 0 <= lo <= hi <= 0.6 + 1e-12
        lo, hi = reg["bounds"]["mcar.rate"]
        assert 0 <= lo <= hi <= 0.3 + 1e-12
        assert all(0 <= a <= b <= 1 for a, b in reg["bounds_unit"].values())
    assert "single linkage" in r.atlas.region_definition


def test_family_size_fixed_when_members_untested(env_case):
    """A locked member that cannot be evaluated stays in the family with p = 1."""
    m, X, y = env_case
    sc = [{"operator": "gaussian_noise", "params": {"scale": [0, 3.0]}}]
    r = StressTest(m, search="sobol", scenarios=sc).run(
        X[1000:2500],
        y[1000:2500],
        confirm=(X[2500:], y[2500:]),
        metric="accuracy",
        threshold=0.95,
        budget=Budget(max_evaluations=20, confirmation_evaluations=6, max_seconds=600),
        n_boot=30,
    )
    c = r.confirmation
    assert c["family_size"] == len(c["scenarios"])


def test_selection_orders_envelope_first():
    from types import SimpleNamespace

    from robustera.scenarios import ScenarioSpace

    space = ScenarioSpace([{"operator": "mcar", "params": {"rate": [0, 1]}}])

    def rec(rate, margin, status="fail"):
        return SimpleNamespace(
            split="search",
            u=np.array([rate]),
            margin=margin,
            status=status,
            key=f"k{rate}",
            values={"mcar.rate": rate},
        )

    recs = [rec(0.9, -0.5), rec(0.8, -0.4), rec(0.2, -0.01), rec(0.1, None, "error")]
    chosen = _select_for_confirmation(space, recs, [], 2, True, {"mcar.rate": [0, 0.3]})
    assert {c["key"] for c in chosen} == {"k0.2", "k0.1"}


def test_resume_refuses_different_model_or_spec(env_case, tmp_path):
    """A checkpoint from another model/threshold must not be reused."""
    from sklearn.ensemble import RandomForestClassifier

    from robustera.core.errors import InvalidRunSpecError

    m, X, y = env_case
    sc = [{"operator": "gaussian_noise", "params": {"scale": [0, 2.0]}}]
    ck = tmp_path / "ck.jsonl"
    kw = dict(metric="accuracy", budget=10, n_boot=20, checkpoint=ck, sweep_points=0)
    StressTest(m, scenarios=sc).run(X[1000:1600], y[1000:1600], threshold=0.8, **kw)
    # simulate an interruption by truncating the checkpoint of a finished run
    StressTest(m, scenarios=sc).run(X[1000:1600], y[1000:1600], threshold=0.8, **kw)
    assert ck.exists()
    lines = ck.read_text(encoding="utf-8").splitlines()
    ck.write_text("\n".join(lines[:4]) + "\n", encoding="utf-8")  # header + first records
    m2 = RandomForestClassifier(n_estimators=20, random_state=0).fit(X[:1000], y[:1000])
    with pytest.raises(InvalidRunSpecError, match="different run"):
        StressTest(m2, scenarios=sc).run(
            X[1000:1600], y[1000:1600], threshold=0.8, resume=True, **kw
        )
    with pytest.raises(InvalidRunSpecError, match="spec_sha256"):
        StressTest(m, scenarios=sc).run(
            X[1000:1600], y[1000:1600], threshold=0.95, resume=True, **kw
        )
    # identical run resumes fine
    r = StressTest(m, scenarios=sc).run(
        X[1000:1600], y[1000:1600], threshold=0.8, resume=True, **kw
    )
    assert r.decision in ("pass", "fail")


@pytest.fixture(scope="module")
def saved_run(env_case, tmp_path_factory):
    m, X, y = env_case
    sc = [{"operator": "gaussian_noise", "params": {"scale": [0, 3.0]}}]
    r = StressTest(m, scenarios=sc).run(
        X[1000:1500],
        y[1000:1500],
        confirm=(X[1500:2000], y[1500:2000]),
        metric="accuracy",
        threshold=0.85,
        budget=Budget(max_evaluations=14, confirmation_evaluations=4),
        n_boot=50,
        envelope={"gaussian_noise.scale": [0, 3.0]},
    )
    out = tmp_path_factory.mktemp("bundle") / "run"
    r.save(out)
    return m, X, y, out, r


def test_replay_ok_on_untouched_bundle(saved_run):
    from robustera.core.replay import replay

    m, X, y, out, r = saved_run
    rep = replay(out, m, (X[1000:1500], y[1000:1500]), (X[1500:2000], y[1500:2000]))
    assert rep.ok, rep.to_dict()
    assert rep.conclusions_verified


def test_replay_detects_tampered_conclusions(saved_run, tmp_path):
    """A report whose conclusions were edited must not replay as ok."""
    import json
    import shutil

    from robustera.core.replay import replay

    m, X, y, out, r = saved_run
    t = tmp_path / "tampered"
    shutil.copytree(out, t)
    doc = json.loads((t / "report.json").read_text(encoding="utf-8"))
    doc["decision"] = "pass" if doc["decision"] != "pass" else "fail"
    for e in doc["confirmation"]["scenarios"]:
        e["confirmed"] = not e["confirmed"]
        e["p_value"] = 0.9
    doc["confirmation"]["lock_hash"] = "0" * 64
    (t / "report.json").write_text(json.dumps(doc), encoding="utf-8")
    rep = replay(t, m, (X[1000:1500], y[1000:1500]), (X[1500:2000], y[1500:2000]))
    assert not rep.ok
    whats = {c["what"].split("[")[0] for c in rep.conclusion_mismatches}
    assert {"decision", "confirmation.lock_hash", "p_value", "confirmed"} <= whats


def test_partial_replay_is_not_ok(saved_run):
    from robustera.core.replay import replay

    m, X, y, out, r = saved_run
    rep = replay(out, m, (X[1000:1500], y[1000:1500]))
    assert not rep.ok and rep.missing_splits == ["confirm"]


def test_compare_records_model_errors_and_global_correction(env_case):
    """A model that crashes under a scenario is a finding, not a crash; K=3 with
    correction_scope='all' corrects across every pair."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    from robustera.core.compare import compare_models

    m, X, y = env_case
    hgb = HistGradientBoostingClassifier(max_iter=30, random_state=0).fit(X[:1000], y[:1000])
    imp = make_pipeline(SimpleImputer(), LogisticRegression()).fit(X[:1000], y[:1000])
    sc = [{"operator": "mcar", "params": {"rate": [0.0, 0.5]}}]
    res = compare_models(
        {"hgb": hgb, "lr_raw": m, "lr_imputed": imp},
        X[1000:1600],
        y[1000:1600],
        metric="accuracy",
        scenarios=sc,
        n_scenarios=6,
        seed=0,
        correction_scope="all",
    )
    s = res.summary
    assert s["lr_raw - hgb"]["errors_model"] > 0  # LR cannot handle NaN
    assert s["lr_imputed - hgb"]["errors_model"] == 0
    assert all(v["correction_scope"] == "all" for v in s.values())
    n_tests = sum(r.get("p_adjusted") is not None for rows in res.pairs.values() for r in rows)
    assert res.n_boot >= int(np.ceil(4.0 * 2 * n_tests / 0.05)) - 1


def test_overlapping_splits_warned_or_refused(env_case):
    """Near-duplicate confirmation data is detected by row hashing."""
    from robustera.core.errors import InvalidRunSpecError, RobusteraWarning

    m, X, y = env_case
    sc = [{"operator": "gaussian_noise", "params": {"scale": [0, 1.0]}}]
    kw = dict(metric="accuracy", threshold=0.5, budget=4, n_boot=20, sweep_points=0)
    with pytest.raises(InvalidRunSpecError, match="are copies of search rows"):
        StressTest(m, scenarios=sc).run(
            X[1000:1500], y[1000:1500], confirm=(X[1001:1500], y[1001:1500]), **kw
        )
    Xc = np.vstack([X[1500:1980], X[1000:1020]])  # 4% overlap
    yc = np.concatenate([y[1500:1980], y[1000:1020]])
    with pytest.warns(RobusteraWarning, match="not fully independent"):
        r = StressTest(m, scenarios=sc).run(X[1000:1500], y[1000:1500], confirm=(Xc, yc), **kw)
    ov = r.manifest["data"]["confirm"]["row_overlap_with_search"]
    assert abs(ov["in_search"] - 0.04) < 1e-9 and abs(ov["leak"] - 0.04) < 0.025
