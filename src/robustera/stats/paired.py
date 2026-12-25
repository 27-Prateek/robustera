"""Paired bootstrap comparisons on identical rows.

Pairing matters: two models (or a model before/after a perturbation) evaluated on the
*same* rows have strongly correlated errors, and resampling rows jointly removes that
shared variance from the comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robustera.core.errors import MetricUnavailable
from robustera.metrics.registry import MetricContext, get_metric
from robustera.stats.bootstrap import bootstrap_indices, resampling_unit


@dataclass
class PairedResult:
    metric: str
    estimate: float  # M(a) - M(b)
    lower: float
    upper: float
    se: float
    p_two_sided: float
    n_boot: int
    unit: str
    value_a: float
    value_b: float

    def to_dict(self) -> dict[str, float | str | int]:
        return self.__dict__.copy()


def paired_difference(
    metric: str,
    ctx_a: MetricContext,
    ctx_b: MetricContext,
    rng: np.random.Generator,
    *,
    n_boot: int = 1000,
    level: float = 0.95,
    clusters: np.ndarray | None = None,
    block_size: int | None = None,
) -> PairedResult:
    """Bootstrap CI and two-sided p-value for ``M(a) - M(b)`` on the same rows."""
    if len(ctx_a.y_pred) != len(ctx_b.y_pred):
        raise ValueError("paired comparison requires the same rows in both contexts")
    if ctx_a.y is not None and ctx_b.y is not None and not np.array_equal(ctx_a.y, ctx_b.y):
        raise ValueError("paired comparison requires identical labels (same rows, same order)")
    m = get_metric(metric)
    va, vb = m(ctx_a), m(ctx_b)
    n = len(ctx_a.y_pred)
    reps = []
    for idx in bootstrap_indices(n, n_boot, rng, clusters=clusters, block_size=block_size):
        try:
            reps.append(m(ctx_a.subset(idx)) - m(ctx_b.subset(idx)))
        except MetricUnavailable:
            continue
    r = np.asarray(reps)
    if len(r) < max(2, 0.9 * n_boot):
        raise MetricUnavailable(f"paired bootstrap failed ({len(r)}/{n_boot} valid replicates)")
    a = (1 - level) / 2
    lo, hi = np.quantile(r, [a, 1 - a])
    # two-sided p-value by CI inversion around 0 (add-one smoothed)
    p = 2 * min((np.sum(r <= 0) + 1) / (len(r) + 1), (np.sum(r >= 0) + 1) / (len(r) + 1))
    return PairedResult(
        metric,
        float(va - vb),
        float(lo),
        float(hi),
        float(r.std(ddof=1)),
        float(min(1.0, p)),
        len(r),
        resampling_unit(clusters, block_size),
        float(va),
        float(vb),
    )
