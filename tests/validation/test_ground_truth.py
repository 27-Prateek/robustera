"""Fast ground-truth regression checks (the full study is benchmarks/ground_truth.py).

Each case has an analytically known answer; assertions use wide margins so that they
guard against regressions in correctness without being sensitive to sampling noise.
"""

from __future__ import annotations

import math
import warnings

import pytest
from benchmarks import ground_truth as G

pytestmark = pytest.mark.filterwarnings("ignore")


def _no_clear_false_confirmation(r: dict, slack: float = 0.01) -> None:
    # a confirmed failure must not be a scenario that truly passes by more than `slack`
    assert all(m < slack for m in r["false_confirmation_true_margins"]), r


@pytest.mark.parametrize("method", ["afbd", "lse"])
def test_planted_failure_is_found_and_located(method: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = G.case_noise1d(0, 0.6, method)
    assert r["decision"] == "fail"
    assert r["n_confirmed"] >= 1
    _no_clear_false_confirmation(r)
    s = r["lsf_values"]["gaussian_noise.scale"]
    assert abs(s - G.S_STAR) < 0.1, s  # least severe failure near the true boundary


def test_clearly_safe_model_passes() -> None:
    r = G.case_noise1d(1, 0.15)
    assert r["decision"] == "pass"
    assert r["n_confirmed"] == 0


def test_lower_is_better_metric_direction() -> None:
    r = G.case_regression(0, 0.8)
    assert r["decision"] == "fail"
    _no_clear_false_confirmation(r)
    assert abs(r["lsf_values"]["gaussian_noise.scale"] - 0.5) < 0.1
    safe = G.case_regression(1, 0.3)
    assert safe["decision"] == "pass"


def test_two_sided_image_failure() -> None:
    r = G.case_image(0, 0.25)
    assert r["decision"] == "fail"
    assert r["confirmed_sides"] == [-1, 1]  # darker and brighter both fail
    _no_clear_false_confirmation(r)


def test_two_dimensional_boundary() -> None:
    r = G.case_noise_mcar(0, 0.6, 0.4)
    assert r["decision"] == "fail"
    assert r["u_linear"]
    assert r["boundary_f1"] is not None and r["boundary_f1"] > 0.8
    _no_clear_false_confirmation(r)


def test_planted_subgroup_failure() -> None:
    r = G.case_subgroup(0)
    assert "b" in r["confirmed"]  # true 0.75 < gate 0.85
    assert "a" not in r["confirmed"] and "a" not in r["search_significant"]


def test_model_comparison_effect_and_null() -> None:
    r = G.case_compare(0)
    assert r["alt_wrong_direction"] == 0
    assert r["alt_significant"] >= math.ceil(0.75 * r["alt_n"])
    assert not r["null_any_significant"]
