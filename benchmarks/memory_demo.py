"""Peak incremental memory of a 10k-row tabular run.

Two measurements, both reported:

* ``peak_traced_mb``: the largest Python-heap peak of a single evaluation (transform +
  prediction + metrics), traced with ``tracemalloc`` by the evaluator
  (``track_memory=True``). NumPy buffers are traced; memory inside native libraries that
  bypass Python's allocator is not.
* ``rss_increase_mb``: growth of the process's maximum resident set size across the whole
  run (``resource.getrusage``; Linux reports KiB). This includes everything, but also
  one-off library imports and caches, so it is an upper bound on what the run itself needs.

Usage: ``python benchmarks/memory_demo.py`` → ``benchmarks/results/memory.json``.
"""

from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import environment, save

from robustera import StressTest


def max_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 if sys.platform != "darwin" else r / 2**20


def main() -> None:
    X, y = make_classification(n_samples=30_000, n_features=20, n_informative=10, random_state=0)
    model = HistGradientBoostingClassifier(random_state=0, max_iter=100).fit(X[:10_000], y[:10_000])
    Xs, ys = X[10_000:20_000], y[10_000:20_000]  # 10k search rows
    Xc, yc = X[20_000:], y[20_000:]  # 10k confirmation rows
    st = StressTest(
        model,
        scenarios=[
            {"operator": "mcar", "params": {"rate": [0, 0.5]}},
            {"operator": "gaussian_noise", "params": {"scale": [0, 1.5]}},
        ],
    )
    rss0 = max_rss_mb()
    t0 = time.perf_counter()
    res = st.run(
        Xs,
        ys,
        confirm=(Xc, yc),
        metric="accuracy",
        threshold=0.85,
        budget=40,
        seed=0,
        track_memory=True,
    )
    secs = time.perf_counter() - t0
    peaks = [r.peak_memory_mb for r in res.records if r.peak_memory_mb is not None]
    out = {
        "rows_search": len(ys),
        "rows_confirm": len(yc),
        "features": X.shape[1],
        "model": "HistGradientBoostingClassifier(max_iter=100)",
        "evaluations": len(res.records),
        "peak_traced_mb": float(max(peaks)),
        "median_traced_mb": float(np.median(peaks)),
        "input_size_mb": float(Xs.nbytes / 2**20),
        "rss_before_mb": rss0,
        "rss_increase_mb": max_rss_mb() - rss0,
        "seconds": secs,
        "environment": environment(),
    }
    save("memory", out)
    print(
        {
            k: (round(v, 2) if isinstance(v, float) else v)
            for k, v in out.items()
            if k != "environment"
        }
    )


if __name__ == "__main__":
    main()
