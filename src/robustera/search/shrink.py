"""Failure shrinking: move an observed failure toward the clean (mildest) scenario.

Inspired by test-case reduction in property-based testing and delta debugging: a failure
at extreme severities is less actionable than the *least severe* failure that still
reproduces. Starting from an observed failing point, each dimension (largest displacement
first) is bisected on the segment between the mildest value and the current value, keeping
the most lenient point that is still *observed* to fail. Categorical dimensions are tried
at their mildest choice. Constraints are respected.

The result is an observed failure that is locally minimal along coordinate directions at
the bisection resolution — not a proof of global minimality.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from robustera.scenarios.spec import ScenarioSpace


@dataclass
class ShrinkResult:
    start: dict[str, Any]
    result: dict[str, Any]
    start_margin: float
    result_margin: float
    evaluations: int
    steps: list[dict[str, Any]] = field(default_factory=list)
    start_severity: float = 0.0
    result_severity: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": self.start,
            "result": self.result,
            "start_margin": self.start_margin,
            "result_margin": self.result_margin,
            "evaluations": self.evaluations,
            "start_severity": self.start_severity,
            "result_severity": self.result_severity,
            "steps": self.steps,
        }


def shrink_failure(
    space: ScenarioSpace,
    start_u: np.ndarray,
    start_margin: float,
    evaluate: Callable[[np.ndarray], float | None],
    max_evaluations: int,
    bisection_steps: int = 4,
) -> ShrinkResult:
    """Shrink a failing point. ``evaluate(u)`` returns the observed margin (``None`` if the
    point could not be evaluated, e.g. budget exhausted)."""
    anchor = space.encode(space.mildest())
    cur = np.asarray(start_u, dtype=float).copy()
    cur_g = float(start_margin)
    used = 0
    steps: list[dict[str, Any]] = []
    order = np.argsort(-np.abs(cur - anchor))
    for j in order:
        d = space.dimensions[j]
        if abs(cur[j] - anchor[j]) < 1e-12:
            continue
        if d.kind == "categorical":
            cand = cur.copy()
            cand[j] = anchor[j]
            trials = [cand]
        else:
            trials = []
        if d.kind != "categorical":
            lo, hi = 0.0, 1.0  # fraction of the way from anchor to current value
            for _ in range(bisection_steps):
                if used >= max_evaluations:
                    break
                mid = 0.5 * (lo + hi)
                cand = cur.copy()
                cand[j] = anchor[j] + mid * (cur[j] - anchor[j])
                cand = space.snap(cand)
                if not space.is_valid(space.decode(cand)):
                    lo = mid
                    continue
                g = evaluate(cand)
                used += 1
                if g is None:
                    break
                steps.append({"dim": d.name, "value": space.decode(cand)[d.name], "margin": g})
                if g < 0:
                    # the milder point fails: it becomes the new end of the segment, and the
                    # known-passing fraction ``lo`` is rescaled to the shorter segment
                    cur, cur_g = cand, g
                    lo, hi = lo / mid, 1.0
                else:
                    lo = mid
            continue
        for cand in trials:
            if used >= max_evaluations or not space.is_valid(space.decode(cand)):
                continue
            g = evaluate(cand)
            used += 1
            if g is None:
                continue
            steps.append({"dim": d.name, "value": space.decode(cand)[d.name], "margin": g})
            if g < 0:
                cur, cur_g = cand, g
    return ShrinkResult(
        start=space.decode(start_u),
        result=space.decode(cur),
        start_margin=float(start_margin),
        result_margin=float(cur_g),
        evaluations=used,
        steps=steps,
        start_severity=space.severity(space.decode(start_u)),
        result_severity=space.severity(space.decode(cur)),
    )
