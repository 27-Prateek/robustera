"""The failure atlas: observed evidence and surrogate predictions, kept separate.

* **Observed**: every evaluated scenario with its margin, CI and three-valued status;
  failing scenarios (``margin < 0`` or a model error) are grouped into regions by single
  linkage in unit-cube coordinates with a density-scaled cut. Region bounds are reported
  in parameter units (``bounds``) and unit-cube units (``bounds_unit``).
* **Predicted**: a surrogate fitted to all observed margins classifies a reference set of
  valid points as ``predicted_fail`` (P(g<0) >= 1-alpha), ``predicted_pass``
  (P(g<0) <= alpha) or ``unknown``. Volumes are fractions of the *valid* space.

Predicted regions are interpolations, not evidence, and are labelled as such everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.stats import norm

from robustera.core.evaluator import EvaluationRecord, error_sentinel, is_failure
from robustera.core.rng import derive_seed
from robustera.scenarios.spec import ScenarioSpace
from robustera.search.base import candidate_pool
from robustera.search.surrogates import make_surrogate


@dataclass
class FailureAtlas:
    dimensions: list[str]
    n_observed: int
    n_failed: int
    n_uncertain: int
    n_errors: int
    regions: list[dict[str, Any]]
    predicted: dict[str, Any] | None
    curves: dict[str, Any] = field(default_factory=dict)
    least_severe_failure: dict[str, Any] | None = None
    region_definition: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimensions": self.dimensions,
            "n_observed": self.n_observed,
            "n_failed": self.n_failed,
            "n_uncertain": self.n_uncertain,
            "n_errors": self.n_errors,
            "regions": self.regions,
            "predicted": self.predicted,
            "curves": self.curves,
            "least_severe_failure": self.least_severe_failure,
            "region_definition": self.region_definition,
        }


def failure_regions(U: np.ndarray, link_distance: float) -> np.ndarray:
    """Cluster labels (1..k) of failing points by single linkage."""
    if len(U) == 0:
        return np.empty(0, dtype=int)
    if len(U) == 1:
        return np.ones(1, dtype=int)
    Z = linkage(U, method="single")
    return fcluster(Z, t=link_distance, criterion="distance")


def predict_regions(
    space: ScenarioSpace,
    U: np.ndarray,
    g: np.ndarray,
    se: np.ndarray,
    *,
    seed: int,
    alpha: float = 0.05,
    n_reference: int = 4096,
    surrogate: str = "auto",
) -> dict[str, Any] | None:
    """Surrogate-predicted fail/pass/unknown fractions on a valid reference set."""
    if len(g) < max(4, space.ndim + 1):
        return None
    model = make_surrogate(
        surrogate,  # type: ignore[arg-type]
        space.is_continuous,
        space.ndim,
        derive_seed(seed, "atlas"),
    )
    model.fit(U, g, se)
    if space.ndim <= 2 and space.is_continuous:
        k = 64 if space.ndim == 2 else 512
        axes = np.meshgrid(*[np.linspace(0, 1, k)] * space.ndim, indexing="ij")
        R = np.column_stack([a.ravel() for a in axes])
        R = R[space.valid_mask(R)]
    else:
        R = candidate_pool(space, n_reference, derive_seed(seed, "atlas-ref"))
    if len(R) == 0:
        return None
    mu, sd = model.predict(R)
    pf = norm.cdf(-mu / sd)
    labels = np.where(
        pf >= 1 - alpha, "predicted_fail", np.where(pf <= alpha, "predicted_pass", "unknown")
    )
    out: dict[str, Any] = {
        "surrogate": type(model).__name__,
        "alpha": alpha,
        "n_reference": len(R),
        "fraction_predicted_fail": float(np.mean(labels == "predicted_fail")),
        "fraction_predicted_pass": float(np.mean(labels == "predicted_pass")),
        "fraction_unknown": float(np.mean(labels == "unknown")),
        "fraction_mean_fail": float(np.mean(mu < 0)),
    }
    if space.ndim <= 2 and space.is_continuous:
        out["grid"] = {"u": R.tolist(), "mu": mu.tolist(), "sd": sd.tolist()}
    return out


def _region_cut(space: ScenarioSpace, n_evaluated: int, link_fraction: float) -> float:
    """Single-linkage cut in unit-cube distance: at least ``link_fraction * sqrt(d)`` and at
    least twice the typical spacing of ``n`` space-filling points (``sqrt(d) * n^(-1/d)``),
    so that sparse sampling of one connected region is not reported as many regions."""
    d = space.ndim
    spacing = np.sqrt(d) * max(1, n_evaluated) ** (-1.0 / d)
    return float(max(link_fraction * np.sqrt(d), 2.0 * spacing))


def _decoded_bounds(space: ScenarioSpace, pts: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for i, dim in enumerate(space.dimensions):
        vals = [dim.decode(float(x)) for x in pts[:, i]]
        if dim.kind == "categorical":
            out[dim.name] = sorted({str(v) for v in vals})
        else:
            out[dim.name] = [float(min(vals)), float(max(vals))]
    return out


def build_atlas(
    space: ScenarioSpace,
    records: list[EvaluationRecord],
    *,
    seed: int,
    alpha: float = 0.05,
    link_fraction: float = 0.15,
    surrogate: str = "auto",
) -> FailureAtlas:
    recs = [r for r in records if r.u is not None and r.status not in ("invalid", "skipped")]
    finite = [r.margin for r in recs if r.margin is not None]
    sentinel = error_sentinel(finite)
    # errors without a defined margin enter the surrogate at a conservative sentinel value
    usable = [r for r in recs if r.margin is not None or r.status == "error"]
    U = np.array([r.u for r in usable], dtype=float).reshape(-1, space.ndim)
    g = np.array([sentinel if r.margin is None else r.margin for r in usable], dtype=float)
    se = np.array([r.margin_se or 0.0 for r in usable], dtype=float)
    fail_recs = [r for r in usable if is_failure(r)]
    Uf = np.array([r.u for r in fail_recs], dtype=float).reshape(-1, space.ndim)
    cut = _region_cut(space, len(recs), link_fraction)
    labels = failure_regions(Uf, cut)
    regions = []
    for k in sorted(set(labels.tolist())):
        members = [r for r, lab in zip(fail_recs, labels) if lab == k]
        pts = np.array([r.u for r in members], dtype=float)
        mild = min(members, key=lambda r: r.severity if r.severity is not None else 1.0)
        margins = [r.margin for r in members if r.margin is not None]
        regions.append(
            {
                "region": int(k),
                "size": len(members),
                "n_significant": sum(r.status == "fail" for r in members),
                "n_errors": sum(r.status == "error" for r in members),
                "worst_margin": float(min(margins)) if margins else None,
                "bounds": _decoded_bounds(space, pts),
                "bounds_unit": {
                    d.name: [float(pts[:, i].min()), float(pts[:, i].max())]
                    for i, d in enumerate(space.dimensions)
                },
                "least_severe": {
                    "values": mild.values,
                    "margin": mild.margin,
                    "severity": mild.severity,
                    "key": mild.key,
                    "status": mild.status,
                },
            }
        )
    least = None
    if fail_recs:
        m = min(fail_recs, key=lambda r: r.severity if r.severity is not None else 1.0)
        least = {
            "values": m.values,
            "margin": m.margin,
            "severity": m.severity,
            "key": m.key,
            "status": m.status,
            "description": m.description,
        }
    predicted = None
    try:
        predicted = predict_regions(space, U, g, se, seed=seed, alpha=alpha, surrogate=surrogate)
    except (ValueError, np.linalg.LinAlgError):  # pragma: no cover - degenerate inputs
        predicted = None
    return FailureAtlas(
        dimensions=space.names,
        n_observed=len(recs),
        n_failed=len(fail_recs),
        n_uncertain=sum(r.status == "uncertain" for r in recs),
        n_errors=sum(r.status == "error" for r in recs),
        regions=regions,
        predicted=predicted,
        least_severe_failure=least,
        region_definition=(
            "observed failures (margin < 0 or model error) grouped by single linkage at "
            f"unit-cube distance {cut:.3g}; region counts depend on sampling density"
        ),
    )
