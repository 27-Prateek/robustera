"""Reference simulations without Robustera, used to interpret docs/validation.md.

1. ``sd_dependence``: does scaling the noise by the evaluated sample's own standard
   deviation bias a search-split accuracy, or distort its variance?
2. ``bootstrap_coverage``: coverage of a plain percentile row bootstrap (B = 200, as for
   Robustera's search records, and B = 2000) for the 1-D noise case at low error rates,
   and (v2) at the boundary s* with B = 200 and 4,000 repetitions.
3. ``clean_gate``: (v2) the clean-baseline point-estimate rule, recomputed with plain
   numpy on the same seeds as the study's ``case_clean_gate`` (the counts must be equal)
   and on 5,000 fresh seeds (the rate must be close to the binomial probability).

    python benchmarks/reference_sims.py --out benchmarks/results/reference_sims.json
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
from scipy.stats import binom

N = 4000


def sd_dependence(s: float = 0.32492, reps: int = 40000) -> dict:
    """z of a same-sample accuracy (noise scaled by the sample's own sd, as on Robustera's
    search split) and of fresh rows perturbed with that sd (as on the holdout), against the
    truth 1 - atan(s * sd)/pi that the validation study uses."""
    z_same, z_fresh = [], []
    for k in range(reps):
        r = np.random.default_rng(k)
        x = r.standard_normal(N)
        e = r.standard_normal(N)
        sd = x.std()
        t = 1 - math.atan(s * sd) / math.pi
        se = math.sqrt(t * (1 - t) / N)
        z_same.append((np.mean(np.sign(x + s * sd * e) == np.sign(x)) - t) / se)
        x2 = r.standard_normal(N)
        e2 = r.standard_normal(N)
        z_fresh.append((np.mean(np.sign(x2 + s * sd * e2) == np.sign(x2)) - t) / se)
    out = {"s": s, "reps": reps}
    for name, z in (("same", z_same), ("fresh", z_fresh)):
        za = np.asarray(z)
        out[name] = {
            "z_mean": float(za.mean()),
            "z_mean_se": float(za.std() / math.sqrt(reps)),
            "z_sd": float(za.std()),
        }
    return out


def bootstrap_coverage(s: float, B: int, reps: int) -> float:
    hit = 0
    for k in range(reps):
        r = np.random.default_rng(10_000 + k)
        x = r.standard_normal(N)
        e = r.standard_normal(N)
        sd = x.std()
        ok = (np.sign(x + s * sd * e) == np.sign(x)).astype(float)
        t = 1 - math.atan(s * sd) / math.pi
        boot = ok[r.integers(0, N, (B, N))].mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        hit += lo <= t <= hi
    return hit / reps


def clean_gate(k_se: float, seeds: range) -> int:
    """Same data as ground_truth.case_clean_gate: count of holdouts with accuracy < TAU."""
    tau = 0.9
    q = 1.0 - (tau + k_se * math.sqrt(tau * (1 - tau) / N))
    f = 0
    for seed in seeds:
        r = np.random.default_rng(1_200_000 + seed)
        X = r.standard_normal((N, 2))
        y = (X[:, 0] > 0).astype(int)
        yh = np.where(r.random(N) < q, 1 - y, y)
        f += bool(np.mean((X[:, 0] > 0).astype(int) == yh) < tau)
    return f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/results/reference_sims.json")
    a = ap.parse_args()
    out = {
        "sd_dependence": [sd_dependence(s) for s in (0.15, 0.32492, 0.6)],
        "bootstrap_coverage": [
            {"s": s, "B": B, "reps": reps, "coverage": bootstrap_coverage(s, B, reps)}
            for s in (0.02, 0.08, 0.15)
            for B, reps in ((200, 1500), (2000, 600))
        ]
        + [
            {
                "s": 0.32492,
                "B": 200,
                "reps": 4000,
                "coverage": bootstrap_coverage(0.32492, 200, 4000),
            }
        ],
        "clean_gate": [
            {
                "k_se": k,
                "seeds": n,
                "fails": clean_gate(k, range(n)),
                "binomial_p": float(
                    binom.cdf(math.ceil(0.9 * N) - 1, N, 0.9 + k * math.sqrt(0.09 / N))
                ),
            }
            for k, n in ((1.1, 110), (3.0, 300), (1.1, 5000), (3.0, 5000))
        ],
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
