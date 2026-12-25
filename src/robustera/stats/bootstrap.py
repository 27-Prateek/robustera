"""Bootstrap resampling (row, cluster and moving-block) and confidence intervals.

The resampling unit must match the independence structure of the data: rows for i.i.d.
data, clusters (e.g. patients with several records) for grouped data, and blocks for
serially dependent data. The unit is recorded in every report.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from robustera.core.errors import MetricUnavailable

Unit = Literal["row", "cluster", "block"]


def bootstrap_indices(
    n: int,
    n_boot: int,
    rng: np.random.Generator,
    *,
    clusters: np.ndarray | None = None,
    block_size: int | None = None,
) -> list[np.ndarray]:
    """Return ``n_boot`` index arrays for row, cluster or moving-block resampling."""
    if n < 1:
        raise ValueError("cannot bootstrap an empty sample")
    out: list[np.ndarray] = []
    if clusters is not None:
        uniq, inv = np.unique(clusters, return_inverse=True)
        members = [np.flatnonzero(inv == k) for k in range(len(uniq))]
        for _ in range(n_boot):
            pick = rng.integers(0, len(uniq), size=len(uniq))
            out.append(np.concatenate([members[k] for k in pick]))
        return out
    if block_size is not None and block_size > 1:
        b = min(block_size, n)
        n_blocks = int(np.ceil(n / b))
        for _ in range(n_boot):
            starts = rng.integers(0, n - b + 1, size=n_blocks)
            idx = (starts[:, None] + np.arange(b)[None, :]).ravel()[:n]
            out.append(idx)
        return out
    return [rng.integers(0, n, size=n) for _ in range(n_boot)]


def resampling_unit(clusters: np.ndarray | None, block_size: int | None) -> Unit:
    if clusters is not None:
        return "cluster"
    if block_size is not None and block_size > 1:
        return "block"
    return "row"


@dataclass
class BootstrapResult:
    estimate: float
    se: float
    lower: float
    upper: float
    level: float
    n_boot: int
    n_valid: int
    unit: Unit
    replicates: np.ndarray

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "estimate": self.estimate,
            "se": self.se,
            "lower": self.lower,
            "upper": self.upper,
            "level": self.level,
            "n_boot": self.n_boot,
            "n_valid": self.n_valid,
            "unit": self.unit,
        }


def bootstrap_statistic(
    stat: Callable[[np.ndarray], float],
    n: int,
    rng: np.random.Generator,
    *,
    n_boot: int = 1000,
    level: float = 0.95,
    clusters: np.ndarray | None = None,
    block_size: int | None = None,
    min_valid_fraction: float = 0.9,
) -> BootstrapResult:
    """Percentile bootstrap CI for ``stat(indices)``.

    ``stat`` receives an index array and returns a float; replicates for which the
    statistic is undefined (:class:`MetricUnavailable`) are dropped. If fewer than
    ``min_valid_fraction`` replicates are valid the CI is reported as unavailable.
    """
    full = stat(np.arange(n))
    reps = []
    for idx in bootstrap_indices(n, n_boot, rng, clusters=clusters, block_size=block_size):
        try:
            v = stat(idx)
        except MetricUnavailable:
            continue
        if np.isfinite(v):
            reps.append(v)
    arr = np.asarray(reps, dtype=float)
    unit = resampling_unit(clusters, block_size)
    if len(arr) < max(2, min_valid_fraction * n_boot):
        raise MetricUnavailable(f"bootstrap failed: only {len(arr)}/{n_boot} valid replicates")
    a = (1 - level) / 2
    lo, hi = np.quantile(arr, [a, 1 - a])
    return BootstrapResult(
        float(full),
        float(arr.std(ddof=1)),
        float(lo),
        float(hi),
        level,
        n_boot,
        len(arr),
        unit,
        arr,
    )


def one_sided_pvalue(replicates: np.ndarray, threshold: float, alternative: str) -> float:
    """Bootstrap p-value by CI inversion.

    ``alternative="less"`` tests H1: statistic < threshold (H0: >= threshold). The p-value is
    the (add-one smoothed) fraction of replicates on the null side of the threshold.
    """
    r = np.asarray(replicates, dtype=float)
    k = np.sum(r >= threshold) if alternative == "less" else np.sum(r <= threshold)
    return float((k + 1) / (len(r) + 1))
