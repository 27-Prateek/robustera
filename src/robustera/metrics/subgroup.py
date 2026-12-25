"""Subgroup analysis with minimum support, uncertainty and multiplicity control.

For every subgroup level with at least ``min_support`` rows:

* the metric with a bootstrap CI (resampling rows, or clusters when given, *within* the
  subgroup);
* the gate margin ``g`` (sign convention as for scenarios) and a one-sided bootstrap test of
  H1: ``g < 0`` (the subgroup fails the gate);
* p-values adjusted across all supported levels of all group columns (Holm by default).

Missing group values form an explicit ``<missing>`` level (they are never dropped).
The *worst* subgroup by point estimate is reported as exploratory: picking the minimum is
biased downward (winner's curse). Claims should rest on the confirmation analysis: levels
picked by :func:`locked_subgroups` on the search split are re-tested on independent data
with ``subgroup_metrics(..., only=locked)``, whose family stays fixed at the locked set.
Subgroup results are reported but never change the release decision.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from robustera.core.errors import MetricUnavailable
from robustera.core.rng import derive_rng
from robustera.metrics.registry import MetricContext, get_metric
from robustera.stats.bootstrap import bootstrap_statistic, one_sided_pvalue
from robustera.stats.multiplicity import adjust, min_bootstrap_replicates

MISSING = "<missing>"


def _level_labels(arr: np.ndarray) -> list[str]:
    out = []
    for v in arr.tolist():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out.append(MISSING)
        else:
            out.append(str(v))
    return out


def subgroup_metrics(
    metric: str,
    ctx: MetricContext,
    groups: dict[str, np.ndarray],
    min_support: int = 30,
    *,
    threshold: float | None = None,
    seed: int = 0,
    n_boot: int = 500,
    level: float = 0.95,
    alpha: float = 0.05,
    correction: str = "holm",
    clusters: np.ndarray | None = None,
    only: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Metric, CI and (with ``threshold``) a corrected gate test per supported subgroup.

    ``only`` restricts the analysis (and the multiplicity family) to the given
    ``(group, level)`` pairs, which is how locked subgroups are confirmed."""
    m = get_metric(metric)
    sign = 1.0 if m.direction == "higher" else -1.0
    rows: list[dict[str, Any]] = []
    for gname, arr in groups.items():
        labels = np.array(_level_labels(np.asarray(arr, dtype=object)), dtype=object)
        for lev in sorted(set(labels.tolist())):
            if only is not None and (gname, lev) not in only:
                continue
            idx = np.flatnonzero(labels == lev)
            entry: dict[str, Any] = {"group": gname, "level": lev, "support": len(idx)}
            if len(idx) < min_support:
                entry.update(value=None, skipped=f"support {len(idx)} < min_support {min_support}")
            else:
                try:
                    entry.update(value=float(m(ctx.subset(idx))), skipped=None)
                except MetricUnavailable as e:
                    entry.update(value=None, skipped=str(e))
            rows.append(entry)
    if only is not None:  # a locked level absent from this split stays in the family
        present = {(r["group"], r["level"]) for r in rows}
        for gname, lev in only:
            if (gname, lev) not in present:
                rows.append(
                    {
                        "group": gname,
                        "level": lev,
                        "support": 0,
                        "value": None,
                        "skipped": "level absent from this split",
                    }
                )
    supported = [r for r in rows if r["value"] is not None]
    # the family is fixed at lock time: untested members count with p = 1
    family = len(only) if only is not None else len(supported)
    b = n_boot
    if threshold is not None and correction != "none" and family:
        b = max(n_boot, min_bootstrap_replicates(family, alpha, sides=1))
    for r in supported:
        labels = np.array(_level_labels(np.asarray(groups[r["group"]], dtype=object)), dtype=object)
        idx = np.flatnonzero(labels == r["level"])
        sub = ctx.subset(idx)
        cl = None if clusters is None else np.asarray(clusters)[idx]

        def stat(ix: np.ndarray, sub: MetricContext = sub) -> float:
            return float(m(sub.subset(ix)))

        try:
            br = bootstrap_statistic(
                stat,
                len(idx),
                derive_rng(seed, "subgroup", r["group"], r["level"]),
                n_boot=b,
                level=level,
                clusters=cl,
            )
        except (MetricUnavailable, ValueError) as e:
            r["ci_skipped"] = str(e)
            continue
        r.update(lower=br.lower, upper=br.upper, se=br.se, n_boot=b)
        if threshold is not None:
            r["margin"] = sign * (r["value"] - threshold)
            margins = sign * (np.asarray(br.replicates, dtype=float) - threshold)
            r["p_value"] = one_sided_pvalue(margins, 0.0, "less")
    members = rows if only is not None else [r for r in supported if "p_value" in r]
    if threshold is not None and members:
        pv = [r.get("p_value", 1.0) for r in members]
        for r, a in zip(members, adjust(pv, correction)):
            if "p_value" in r:
                r["p_adjusted"] = float(a)
                r["significant_failure"] = bool(a < alpha)
            else:
                r["untested"] = True
                r["significant_failure"] = False
    worst = None
    if supported:
        key = (lambda r: r["value"]) if m.direction == "higher" else (lambda r: -r["value"])
        worst = dict(min(supported, key=key))
        worst["note"] = "exploratory: minimum of point estimates (biased toward failure)"
    return {
        "metric": metric,
        "direction": m.direction,
        "min_support": min_support,
        "threshold": threshold,
        "alpha": alpha,
        "correction": correction,
        "family_size": len(members) if threshold is not None else 0,
        "subgroups": rows,
        "worst": worst,
    }


def locked_subgroups(analysis: dict[str, Any]) -> list[tuple[str, str]]:
    """Subgroups to confirm: supported levels whose search-split margin is below 0."""
    return [
        (r["group"], r["level"])
        for r in analysis["subgroups"]
        if r.get("margin") is not None and r["margin"] < 0
    ]
