"""Regression tests: deterministic outputs pinned for fixed seeds.

If an intentional algorithm change alters these values, update the goldens in the same
commit and explain why in CHANGELOG.md.
"""

import json
from pathlib import Path

import numpy as np

from robustera.core.data import EvalData, TabularSchema
from robustera.scenarios import ScenarioSpace, ScenarioSpec, StepSpec, apply_scenario
from robustera.search import AFBDSearch, History, SobolSearch

_G = json.loads((Path(__file__).parent / "goldens.json").read_text(encoding="utf-8"))
GOLDEN_KEY = _G["scenario_key_prefix"]
GOLDEN_MASK = _G["mcar_mask"]


def test_scenario_key_golden():
    s = ScenarioSpec(steps=(StepSpec(operator="mcar", params={"rate": 0.25}),), seed=42)
    assert s.key()[:16] == GOLDEN_KEY


def test_mcar_mask_golden():
    d = EvalData.build(np.zeros((8, 2)), np.zeros(8))
    out, _ = apply_scenario(
        ScenarioSpec(steps=(StepSpec(operator="mcar", params={"rate": 0.5}),), seed=1),
        d,
        TabularSchema.infer(d.X),
    )
    mask = np.isnan(out.X.to_model_input()).astype(int).ravel().tolist()
    assert mask == GOLDEN_MASK


def test_search_sequences_deterministic():
    sp = ScenarioSpace(
        [
            {"operator": "mcar", "params": {"rate": [0, 1]}},
            {"operator": "gaussian_noise", "params": {"scale": [0, 2]}},
        ]
    )

    def f(u):
        return float(np.hypot(1 - u[0], 1 - u[1]) - 0.6)

    def trajectory(cls):
        s = cls(sp, seed=11)
        h = History(2)
        while len(h) < 20:
            pts = s.propose(h, 1, 20)
            if len(pts) == 0:  # converged / exhausted: callers must stop on an empty batch
                break
            for u in pts:
                h.add(u, f(u), 0.0, 1.0, "x")
        return np.round(np.array(h.U), 12)

    for cls in (SobolSearch, AFBDSearch):
        np.testing.assert_array_equal(trajectory(cls), trajectory(cls))
