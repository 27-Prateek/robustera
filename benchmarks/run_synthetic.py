"""Benchmark 1 — synthetic objectives with analytically known failure boundaries.

Usage::

    python benchmarks/run_synthetic.py [--seeds 10] [--workers 8] [--quick]

Writes ``benchmarks/results/synthetic.json`` and ``synthetic_cost.json``.
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
import zlib
from multiprocessing import Pool
from typing import Any

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")

from harness import (
    METHODS,
    boundary_scores,
    environment,
    failure_yield,
    paired_tests,
    run_method,
    save,
)

from robustera.scenarios import ScenarioSpace

NOISE = 0.02


def _branin(u: np.ndarray) -> float:
    x1, x2 = 15 * u[0] - 5, 15 * u[1]
    b = (
        (x2 - 5.1 / (4 * np.pi**2) * x1**2 + 5 / np.pi * x1 - 6) ** 2
        + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1)
        + 10
    )
    return float(b)


FUNCTIONS: dict[str, tuple[int, Any]] = {
    # convex failure region in the high-severity corner (the typical stress-test shape)
    "corner2d": (2, lambda u: float(np.hypot(1 - u[0], 1 - u[1]) - 0.6)),
    # two disconnected failure regions
    "two_blobs2d": (
        2,
        lambda u: float(
            min(np.hypot(u[0] - 0.8, u[1] - 0.25) - 0.18, np.hypot(u[0] - 0.3, u[1] - 0.85) - 0.15)
        ),
    ),
    # three disconnected regions (Branin minima), small failure volume
    "branin2d": (2, lambda u: _branin(u) / 20.0 - 0.6),
    # wavy boundary in 3-D
    "wavy3d": (3, lambda u: float(0.55 - u[0] - 0.25 * np.sin(6 * u[1]) * u[2])),
    # ellipsoidal boundary in 4-D
    "ellipsoid4d": (
        4,
        lambda u: float(1.0 - (u[0] ** 2 + 0.8 * u[1] ** 2 + 0.6 * u[2] ** 2 + 0.4 * u[3] ** 2)),
    ),
}
GRID_RES = {2: 100, 3: 30, 4: 14}


def make_space(d: int) -> ScenarioSpace:
    return ScenarioSpace(
        [{"operator": "mcar", "name": f"s{i}", "params": {"rate": [0.0, 1.0]}} for i in range(d)]
    )


def reference(d: int) -> np.ndarray:
    k = GRID_RES[d]
    axes = np.meshgrid(*[np.linspace(0, 1, k)] * d, indexing="ij")
    return np.column_stack([a.ravel() for a in axes])


def job(args: tuple[str, str, int, int]) -> dict[str, Any]:
    fname, method, seed, budget = args
    d, f = FUNCTIONS[fname]
    space = make_space(d)
    rng = np.random.default_rng([seed, budget, zlib.crc32(method.encode()), 7])

    def observe(u: np.ndarray) -> tuple[float, float, float]:
        return f(u) + rng.normal(0, NOISE), NOISE, 1.0

    traj = run_method(space, method, seed, observe, budget=budget)
    ref = reference(d)
    truth = np.array([f(r) for r in ref]) < 0
    sc = boundary_scores(traj.U, traj.g, traj.se, ref, truth, seed=seed)
    fy = failure_yield(traj)
    return {
        "function": fname,
        "method": method,
        "seed": seed,
        "budget": budget,
        **sc,
        **fy,
        "n_evals": len(traj.g),
        "seconds": traj.seconds,
        "stop_reason": traj.extra.get("stop_reason"),
    }


def cost_job(args: tuple[str, int, float]) -> dict[str, Any]:
    method, seed, cost_budget = args
    d, f = FUNCTIONS["corner2d"]
    space = make_space(d)
    rng = np.random.default_rng([seed, 99])

    def cost(u: np.ndarray) -> float:  # evaluations at high s0 are ~12x more expensive
        return float(np.exp(2.5 * u[0]))

    def observe(u: np.ndarray) -> tuple[float, float, float]:
        return f(u) + rng.normal(0, NOISE), NOISE, cost(u)

    base = "afbd" if method.startswith("afbd") else method
    opts = {"use_cost": method == "afbd"} if base == "afbd" else {}
    # same plan for every method: evaluations affordable at the mean cost over the space
    mean_cost = (np.exp(2.5) - 1) / 2.5
    traj = run_method(
        space,
        base,
        seed,
        observe,
        cost_budget=cost_budget,
        options=opts,
        planned_evaluations=max(3, int(cost_budget / mean_cost)),
    )
    ref = reference(d)
    truth = np.array([f(r) for r in ref]) < 0
    sc = boundary_scores(traj.U, traj.g, traj.se, ref, truth, seed=seed)
    return {
        "method": method,
        "seed": seed,
        "cost_budget": cost_budget,
        **sc,
        "n_evals": len(traj.g),
        "cost_used": float(traj.cost.sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cost-only", action="store_true", help="run only the cost benchmark")
    a = ap.parse_args()
    budgets = [10, 20, 30, 40, 60, 80] if not a.quick else [10, 20]
    seeds = list(range(2)) if a.quick else [100 + i for i in range(a.seeds)]
    fns = list(FUNCTIONS) if not a.quick else ["corner2d"]
    jobs = list(itertools.product(fns, METHODS, seeds, budgets))
    t0 = time.time()
    rows: list[dict[str, Any]] = []
    if not a.cost_only:
        with Pool(a.workers) as pool:
            rows = pool.map(job, jobs, chunksize=1)
        tests: dict[str, Any] = {}
        for fname, b in itertools.product(fns, budgets):
            table = {
                m: [
                    r["f1"]
                    for r in sorted(rows, key=lambda r: r["seed"])
                    if r["function"] == fname and r["budget"] == b and r["method"] == m
                ]
                for m in METHODS
            }
            tests[f"{fname}@{b}"] = paired_tests(table, "afbd")
        save(
            "synthetic",
            {
                "protocol": "see docs/benchmarks.md",
                "noise_sd": NOISE,
                "seeds": seeds,
                "budgets": budgets,
                "functions": fns,
                "rows": rows,
                "paired_f1_tests": tests,
                "environment": environment(),
                "wall_seconds": time.time() - t0,
            },
        )
    # cost-aware benchmark
    cmethods = ["afbd", "afbd_nocost", "lse", "sobol", "random"]
    cbudgets = [40.0, 80.0, 160.0] if not a.quick else [40.0]
    cjobs = list(itertools.product(cmethods, seeds, cbudgets))
    with Pool(a.workers) as pool:
        crows = pool.map(cost_job, cjobs, chunksize=1)
    ctests = {}
    for b in cbudgets:
        table = {
            m: [
                r["f1"]
                for r in sorted(crows, key=lambda r: r["seed"])
                if r["cost_budget"] == b and r["method"] == m
            ]
            for m in cmethods
        }
        ctests[str(b)] = paired_tests(table, "afbd")
    save(
        "synthetic_cost",
        {
            "function": "corner2d",
            "cost": "exp(2.5*s0)",
            "seeds": seeds,
            "rows": crows,
            "paired_f1_tests": ctests,
            "environment": environment(),
        },
    )
    print(f"done in {time.time() - t0:.0f}s: {len(rows)} + {len(crows)} runs")


if __name__ == "__main__":
    main()
