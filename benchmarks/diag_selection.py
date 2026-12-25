"""Diagnostic: does the small metric-error offset in some ground-truth cases come from
adaptive selection of search records, or from the metric itself?

For the 1-D noise case on a space wider than the boundary ([0, 2 s*], as in
`noise1d:hetero_null`), it runs AFBD and a non-adaptive Sobol design on the same seeds and
reports the mean z = (measured - true) / SE_true per run, split by record phase. Records
from fixed designs (initial design, envelope corners, envelope interior) cannot be
selected on their measured values; records proposed by an adaptive searcher can.

    python benchmarks/diag_selection.py [--runs 300] [--workers 5] [--seed0 0]

Run with seed0 = 0 (the seeds the study's cases share) and seed0 = 2000 (fresh seeds).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmarks import ground_truth as G

HI = 2 * G.S_STAR


def one(args: tuple[int, str]) -> dict:
    seed, method = args
    warnings.simplefilter("ignore")
    from robustera import StressTest

    Xs, ys = G.tab_data(1000 + seed)
    Xh, yh = G.tab_data(500000 + seed)
    res = StressTest(
        G.sign_model(),
        search=method,
        scenarios=[G._scen("gaussian_noise", "scale", 0.0, HI, ["x0"])],
    ).run(
        Xs,
        ys,
        confirm=(Xh, yh),
        metric="accuracy",
        threshold=G.TAU,
        budget=30,
        seed=seed,
        envelope={"gaussian_noise.scale": [0.0, HI]},
    )
    sd = float(Xs[:, 0].std())
    by: dict[str, list[float]] = {}
    for r in res.search_records():
        if r.metrics.get("accuracy") is None:
            continue
        t = G.acc_noise(r.values["gaussian_noise.scale"] * sd)
        by.setdefault(str(getattr(r, "phase", None)), []).append(
            (r.metrics["accuracy"] - t) / G._binom_se(t)
        )
    return {
        "seed": seed,
        "method": method,
        "phase_mean_z": {k: float(np.mean(v)) for k, v in by.items()},
        "phase_n": {k: len(v) for k, v in by.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=0, help="first seed (fresh seeds: 2000)")
    ap.add_argument("--out", default="benchmarks/results/diag_selection.json")
    a = ap.parse_args()
    jobs = [(s, m) for m in ("afbd", "sobol") for s in range(a.seed0, a.seed0 + a.runs)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=G._init_worker) as pool:
        rows = pool.map(one, jobs, chunksize=4)
    summary: dict[str, dict] = {}
    for m in ("afbd", "sobol"):
        mine = [r for r in rows if r["method"] == m]
        phases = sorted({p for r in mine for p in r["phase_mean_z"]})
        summary[m] = {}
        for p in [*phases, "all"]:
            if p == "all":
                vals = [
                    float(
                        np.average(
                            list(r["phase_mean_z"].values()), weights=list(r["phase_n"].values())
                        )
                    )
                    for r in mine
                ]
            else:
                vals = [r["phase_mean_z"][p] for r in mine if p in r["phase_mean_z"]]
            v = np.asarray(vals)
            summary[m][p] = {
                "runs": len(v),
                "mean_z": float(v.mean()),
                "se": float(v.std(ddof=1) / math.sqrt(len(v))),
                "records_per_run": None
                if p == "all"
                else float(np.mean([r["phase_n"].get(p, 0) for r in mine])),
            }
            print(
                f"{m:6s} {p:16s} runs {len(v):4d}  mean z {v.mean():+.3f} "
                f"(SE {v.std(ddof=1) / math.sqrt(len(v)):.3f})"
            )
    Path(a.out).write_text(
        json.dumps(
            {
                "runs": a.runs,
                "seed0": a.seed0,
                "space_hi": HI,
                "seconds": time.time() - t0,
                "summary": summary,
                "rows": rows,
            },
            indent=1,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
