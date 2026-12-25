"""Shared benchmark machinery.

Protocol (pre-registered in docs/benchmarks.md):

* every method gets the same evaluation budget (or, for the cost benchmark, the same cost
  budget) and the same search seeds;
* boundary accuracy is measured with ONE common estimator for all methods — a GP
  (heteroscedastic noise from the observed standard errors) fitted to the points the
  method chose — so the comparison is about *where methods spend evaluations*, not about
  each method's own estimator;
* predicted failure = posterior mean < 0 on a dense reference grid; we report F1 and IoU
  of the predicted failure set against the ground-truth failure set;
* paired comparisons across seeds use the Wilcoxon signed-rank test with Holm correction
  over baselines; we report medians and bootstrap CIs of paired differences.
"""

from __future__ import annotations

import json
import os
import platform
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from robustera.scenarios import ScenarioSpace
from robustera.search import SEARCHERS, History
from robustera.search.surrogates import GPSurrogate, make_surrogate
from robustera.stats.multiplicity import holm

RESULTS = Path(__file__).parent / "results"
METHODS = ("grid", "random", "sobol", "lse", "afbd")


@dataclass
class Trajectory:
    method: str
    seed: int
    U: np.ndarray
    g: np.ndarray
    se: np.ndarray
    cost: np.ndarray
    seconds: float
    extra: dict[str, Any] = field(default_factory=dict)


def run_method(
    space: ScenarioSpace,
    method: str,
    seed: int,
    observe: Callable[[np.ndarray], tuple[float, float, float]],
    budget: int | None = None,
    cost_budget: float | None = None,
    options: dict[str, Any] | None = None,
    planned_evaluations: int | None = None,
) -> Trajectory:
    """Drive a searcher. ``observe(u) -> (margin, se, cost)``.

    Searchers size their initial design from a planned number of *evaluations*. Under a
    cost budget pass ``planned_evaluations`` (e.g. cost budget / mean cost); passing the
    cost budget itself made the initial design swallow the whole run."""
    opts = dict(options or {})
    s = SEARCHERS.get(method)(space, seed=seed, **opts)
    h = History(ndim=space.ndim)
    costs: list[float] = []
    if budget is not None:
        total = budget
    elif planned_evaluations is not None:
        total = planned_evaluations
    else:
        raise ValueError("cost-budgeted runs need planned_evaluations")
    t0 = time.perf_counter()
    while True:
        if budget is not None and len(h) >= budget:
            break
        if cost_budget is not None and sum(costs) >= cost_budget:
            break
        pts = s.propose(h, 1, total)
        if len(pts) == 0:
            break
        for u in pts:
            g, se, c = observe(u)
            h.add(u, g, se, c, "x")
            costs.append(c)
    U, g, se = h.observed()
    return Trajectory(
        method,
        seed,
        U,
        g,
        se,
        np.array(costs),
        time.perf_counter() - t0,
        {"stop_reason": s.stop_reason},
    )


def boundary_scores(
    U: np.ndarray,
    g: np.ndarray,
    se: np.ndarray,
    ref: np.ndarray,
    truth_fail: np.ndarray,
    seed: int = 0,
    surrogate: str = "gp",
) -> dict[str, float]:
    """F1 / IoU / accuracy of the GP-predicted failure set on ``ref``."""
    if len(g) < 3:
        pred = np.zeros(len(ref), dtype=bool)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if surrogate == "gp":
                m = GPSurrogate(seed=seed, n_restarts=1).fit(U, g, se)
            else:
                m = make_surrogate("forest", False, U.shape[1], seed).fit(U, g, se)
            mu, _ = m.predict(ref)
        pred = mu < 0
    tp = float(np.sum(pred & truth_fail))
    fp = float(np.sum(pred & ~truth_fail))
    fn = float(np.sum(~pred & truth_fail))
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    acc = float(np.mean(pred == truth_fail))
    return {"f1": f1, "iou": iou, "accuracy": acc}


def checkpoints_scores(
    traj: Trajectory,
    ref: np.ndarray,
    truth_fail: np.ndarray,
    checkpoints: list[int],
    surrogate: str = "gp",
) -> dict[int, dict]:
    out = {}
    for n in checkpoints:
        if n > len(traj.g):
            continue
        out[n] = boundary_scores(
            traj.U[:n],
            traj.g[:n],
            traj.se[:n],
            ref,
            truth_fail,
            seed=traj.seed,
            surrogate=surrogate,
        )
    return out


def failure_yield(traj: Trajectory, n: int | None = None, link: float = 0.15) -> dict[str, float]:
    from robustera.core.atlas import failure_regions

    g = traj.g[:n]
    U = traj.U[:n]
    fails = g < 0
    regions = failure_regions(U[fails], link * np.sqrt(U.shape[1])) if fails.any() else []
    return {
        "n_fail": int(fails.sum()),
        "fail_fraction": float(fails.mean()) if len(g) else 0.0,
        "n_regions": int(len(set(np.asarray(regions).tolist()))),
    }


def evals_to_target(scores: dict[int, dict], target: float, key: str = "f1") -> int | None:
    for n in sorted(scores):
        if scores[n][key] >= target:
            return n
    return None


def paired_tests(
    table: dict[str, list[float]], reference: str = "afbd", higher_is_better: bool = True
) -> dict[str, dict[str, Any]]:
    """Wilcoxon signed-rank of reference vs each other method (Holm across methods)."""
    ref = np.asarray(table[reference], dtype=float)
    rows, pvals = {}, []
    others = [m for m in table if m != reference]
    rng = np.random.default_rng(0)
    for m in others:
        other = np.asarray(table[m], dtype=float)
        d = ref - other if higher_is_better else other - ref
        try:
            p = float(wilcoxon(d, zero_method="zsplit").pvalue) if np.any(d != 0) else 1.0
        except ValueError:
            p = 1.0
        boots = [np.median(d[rng.integers(0, len(d), len(d))]) for _ in range(2000)]
        rows[m] = {
            "median_improvement": float(np.median(d)),
            "ci95": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
            "wins": int(np.sum(d > 0)),
            "losses": int(np.sum(d < 0)),
            "ties": int(np.sum(d == 0)),
            "p": p,
        }
        pvals.append(p)
    for m, a in zip(others, holm(pvals)):
        rows[m]["p_holm"] = float(a)
    return rows


def environment() -> dict[str, Any]:
    from robustera.core.environment import environment_info

    info = environment_info()
    info["cpu"] = platform.processor() or platform.machine()
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            info["mem_total_kb"] = int(fh.readline().split()[1])
    except OSError:
        pass
    info["omp_threads"] = os.environ.get("OMP_NUM_THREADS")
    return info


def save(name: str, payload: dict[str, Any]) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8")
    return p
