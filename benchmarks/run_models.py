"""Benchmark 2/3 — real models on tabular data and a small CNN on images.

For a fixed scenario seed the metric M(s) is a deterministic function of the scenario
(common random numbers), so its failure boundary can be obtained by brute force on a dense
grid. Each search method then gets a small budget; we measure boundary F1/IoU on the grid
(common GP estimator), failure yield, and the number of failures *independently confirmed*
on a held-out split (locked family, one-sided bootstrap, Holm).

Usage::

    python benchmarks/run_models.py [--seeds 5] [--workers 7] [--quick] [--no-vision]
"""

from __future__ import annotations

import argparse
import itertools
import os
import time
import tracemalloc
from multiprocessing import Pool
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from harness import METHODS, boundary_scores, environment, failure_yield, paired_tests, save

from robustera import Budget, StressTest
from robustera.adapters import wrap_model
from robustera.core.data import EvalData, Table, TabularSchema
from robustera.core.evaluator import Evaluator, Gate
from robustera.scenarios import ScenarioSpace

SCEN_SEED = 12345
# Ranges and the gate (clean accuracy - 0.05) were fixed after two pilot runs
# (--quick, seeds 0-1, breast_cancer/hgb + vision) and then frozen; final runs use
# search seeds starting at FINAL_SEED_OFFSET so that pilot and final seeds never overlap.
TAB_SPACE = [
    {"operator": "mcar", "params": {"rate": [0.0, 0.3]}},
    {"operator": "gaussian_noise", "params": {"scale": [0.0, 0.8]}},
]
IMG_SPACE = [
    {"operator": "gaussian_blur", "params": {"sigma": [0.0, 1.0]}},
    {"operator": "sensor_noise", "params": {"sigma": [0.0, 0.2]}},
]
GATE_DROP = 0.05
FINAL_SEED_OFFSET = 100


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    from sklearn import datasets

    if name == "breast_cancer":
        return datasets.load_breast_cancer(return_X_y=True)
    if name == "digits":
        return datasets.load_digits(return_X_y=True)
    if name == "synthetic":
        return datasets.make_classification(
            n_samples=4000,
            n_features=12,
            n_informative=6,
            n_redundant=2,
            class_sep=1.0,
            random_state=0,
        )
    raise ValueError(name)


def make_model(kind: str) -> Any:
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "logreg":
        return make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=3000))
    if kind == "rf":
        return make_pipeline(
            SimpleImputer(), RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=1)
        )
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=100, random_state=0)
    raise ValueError(kind)


def splits(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, ...]:
    from sklearn.model_selection import train_test_split

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.6, random_state=0, stratify=y)
    Xs, Xc, ys, yc = train_test_split(Xte, yte, test_size=0.5, random_state=1, stratify=yte)
    return Xtr, ytr, Xs, ys, Xc, yc


def evaluate_config(
    adapter: Any,
    steps: list[dict],
    search: EvalData,
    confirm: EvalData,
    schema: TabularSchema | None,
    threshold: float,
    seeds: list[int],
    budgets: list[int],
    grid_k: int,
    label: str,
) -> dict[str, Any]:
    """Ground truth by brute force, then the *shipped pipeline* (``run_stress``: baseline,
    axis sweeps, search, locked confirmation) for every method at equal budget.

    The perturbation seed is fixed (``SCEN_SEED``) so the truth grid and every run see the
    same perturbation realisations; only the searcher seed varies. Each run uses a fresh
    evaluator (no cache shared with the truth grid or other runs)."""
    space = ScenarioSpace(steps)
    gate = Gate(metric="accuracy", threshold=threshold)
    truth_ev = Evaluator(adapter, [gate], ["accuracy"], schema=schema, seed=SCEN_SEED, n_boot=20)
    t0 = time.perf_counter()
    axes = np.meshgrid(*[np.linspace(0, 1, grid_k)] * space.ndim, indexing="ij")
    ref = np.column_stack([a.ravel() for a in axes])
    truth_g = []
    for u in ref:
        v = space.decode(u)
        r = truth_ev.evaluate(space.to_scenario(v, SCEN_SEED), search, phase="truth")
        truth_g.append(-np.inf if r.status == "error" else r.margin)
    truth = np.asarray(truth_g, dtype=float) < 0
    truth_seconds = time.perf_counter() - t0
    rows = []
    for method, seed, budget in itertools.product(METHODS, seeds, budgets):
        tracemalloc.start()
        res = StressTest(adapter, scenarios=steps, search=method, search_seed=seed).run(
            search.X,
            search.y,
            confirm=(confirm.X, confirm.y),
            metric="accuracy",
            threshold=threshold,
            seed=SCEN_SEED,
            n_boot=100,
            budget=Budget(max_evaluations=budget, confirmation_evaluations=6),
        )
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        recs = [
            r
            for r in res.records
            if r.split == "search"
            and r.u is not None
            and (r.margin is not None or r.status == "error")
        ]
        U = np.array([r.u for r in recs], dtype=float).reshape(-1, space.ndim)
        g = np.array([-1.0 if r.margin is None else r.margin for r in recs], dtype=float)
        se = np.array([r.margin_se or 0.0 for r in recs], dtype=float)
        sc = boundary_scores(U, g, se, ref, truth, seed=seed)

        class _T:  # minimal trajectory view for failure_yield
            pass

        tv = _T()
        tv.U, tv.g = U, g  # type: ignore[attr-defined]
        fy = failure_yield(tv)  # type: ignore[arg-type]
        conf = res.confirmation or {}
        b = res.manifest["budget"]
        rows.append(
            {
                "config": label,
                "method": method,
                "seed": seed,
                "budget": budget,
                **sc,
                **fy,
                "n_evals": int(b["evaluations"]),
                "n_sweep": sum(r.phase == "sweep" for r in res.records),
                "confirmed": int(conf.get("n_confirmed", 0)),
                "locked": int(conf.get("family_size", 0)),
                "decision": res.decision,
                "stop_reason": res.manifest["searcher"]["stop_reason"],
                "run_seconds": res.seconds,
                "peak_traced_mb": peak / 2**20,
            }
        )
    return {
        "rows": rows,
        "truth_fail_fraction": float(truth.mean()),
        "truth_evaluations": len(ref),
        "truth_seconds": truth_seconds,
        "threshold": threshold,
    }


def tabular_job(args: tuple[str, str, list[int], list[int], int]) -> dict[str, Any]:
    dname, mkind, seeds, budgets, grid_k = args
    X, y = load(dname)
    Xtr, ytr, Xs, ys, Xc, yc = splits(X, y)
    model = make_model(mkind).fit(Xtr, ytr)
    adapter = wrap_model(model)
    search = EvalData.build(Xs, ys, name="search")
    confirm = EvalData.build(Xc, yc, name="confirm")
    schema = TabularSchema.infer(search.X) if isinstance(search.X, Table) else None
    clean = float(np.mean(model.predict(Xs) == ys))
    thr = round(clean - GATE_DROP, 4)  # gate: at most GATE_DROP below clean accuracy
    out = evaluate_config(
        adapter, TAB_SPACE, search, confirm, schema, thr, seeds, budgets, grid_k, f"{dname}/{mkind}"
    )
    out.update(dataset=dname, model=mkind, clean_accuracy=clean, n_search=len(ys))
    return out


def vision_job(args: tuple[list[int], list[int], int]) -> dict[str, Any]:
    import torch
    from sklearn.datasets import load_digits

    from robustera.adapters.torch import TorchAdapter

    seeds, budgets, grid_k = args
    torch.set_num_threads(1)
    d = load_digits()
    imgs = (d.images / 16.0).astype(np.float32)
    y = d.target
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(y))
    tr, se_idx, co = perm[:900], perm[900:1350], perm[1350:]
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Conv2d(1, 16, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.MaxPool2d(2),
        torch.nn.Flatten(),
        torch.nn.Linear(16 * 16, 10),
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    xt, yt = torch.from_numpy(imgs[tr, None]), torch.from_numpy(y[tr])
    for _ in range(150):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(net(xt), yt).backward()
        opt.step()
    adapter = TorchAdapter(net, classes=list(range(10)), batch_size=512)
    search = EvalData.build(imgs[se_idx], y[se_idx], name="search")
    confirm = EvalData.build(imgs[co], y[co], name="confirm")
    clean = float(np.mean(adapter.predict(imgs[se_idx]) == y[se_idx]))
    thr = round(clean - GATE_DROP, 4)
    out = evaluate_config(
        adapter, IMG_SPACE, search, confirm, None, thr, seeds, budgets, grid_k, "digits-cnn/vision"
    )
    out.update(dataset="digits-images", model="cnn", clean_accuracy=clean, n_search=len(se_idx))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-vision", action="store_true")
    a = ap.parse_args()
    seeds = list(range(2)) if a.quick else [FINAL_SEED_OFFSET + i for i in range(a.seeds)]
    budgets = [15, 30, 60] if not a.quick else [15]
    grid_k = 30 if not a.quick else 10
    dsets = ["breast_cancer", "digits", "synthetic"] if not a.quick else ["breast_cancer"]
    models = ["logreg", "rf", "hgb"] if not a.quick else ["hgb"]
    t0 = time.time()
    jobs = [(dn, mk, seeds, budgets, grid_k) for dn in dsets for mk in models]
    with Pool(a.workers) as pool:
        configs = pool.map(tabular_job, jobs, chunksize=1)
        vision = None
        if not a.no_vision:
            vision = pool.apply(
                vision_job, ((seeds, [15, 30] if not a.quick else [15], 25 if not a.quick else 8),)
            )
    all_cfg = configs + ([vision] if vision else [])
    tests = {}
    for cfg in all_cfg:
        rows = cfg["rows"]
        for b in sorted({r["budget"] for r in rows}):
            for key in ("f1", "confirmed"):
                table = {
                    m: [
                        r[key]
                        for r in sorted(rows, key=lambda r: r["seed"])
                        if r["method"] == m and r["budget"] == b
                    ]
                    for m in METHODS
                }
                tests[f"{rows[0]['config']}@{b}:{key}"] = paired_tests(table, "afbd")
    save(
        "models",
        {
            "protocol": "see docs/benchmarks.md",
            "scenario_seed": SCEN_SEED,
            "seeds": seeds,
            "configs": all_cfg,
            "paired_tests": tests,
            "environment": environment(),
            "wall_seconds": time.time() - t0,
        },
    )
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
