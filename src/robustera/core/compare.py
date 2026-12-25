"""Paired comparison of several models on identical samples and scenarios.

Each scenario is applied **once** (same seed, same transformed rows) and every model
predicts on exactly that data. Differences against a reference model are tested with a
paired bootstrap that uses identical resampling indices for all models, and p-values are
Holm-corrected across the scenario family for every model pair.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from robustera.adapters import BaseAdapter, wrap_model
from robustera.core.data import EvalData, Table, TabularSchema
from robustera.core.errors import InvalidRunSpecError, InvalidScenarioError, MetricUnavailable
from robustera.core.rng import derive_rng
from robustera.metrics.registry import MetricContext, get_metric
from robustera.scenarios.spec import ScenarioSpace, ScenarioSpec, apply_scenario
from robustera.search.base import GridSearch, History, SobolSearch
from robustera.stats.multiplicity import adjust, min_bootstrap_replicates
from robustera.stats.paired import paired_difference


@dataclass
class ComparisonResult:
    metric: str
    direction: str
    reference: str
    models: list[str]
    scenarios: list[dict[str, Any]]
    values: dict[str, list[float | None]]
    pairs: dict[str, list[dict[str, Any]]]
    correction: str
    alpha: float
    n_boot: int = 0
    summary: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "direction": self.direction,
            "reference": self.reference,
            "models": self.models,
            "scenarios": self.scenarios,
            "values": self.values,
            "pairs": self.pairs,
            "correction": self.correction,
            "alpha": self.alpha,
            "n_boot": self.n_boot,
            "summary": self.summary,
        }

    def to_csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["scenario", *self.models])
        for i, s in enumerate(self.scenarios):
            w.writerow([s["description"], *[self.values[m][i] for m in self.models]])
        return buf.getvalue()


def compare_models(
    models: Mapping[str, Any],
    X: Any,
    y: Any,
    *,
    metric: str,
    scenarios: Sequence[Mapping[str, Any]],
    constraints: Sequence[Mapping[str, Any]] = (),
    design: str = "sobol",
    n_scenarios: int = 16,
    seed: int = 0,
    n_boot: int = 1000,
    alpha: float = 0.05,
    correction: str = "holm",
    task: str | None = None,
    categorical: Sequence[str] | None = None,
    clusters: Any = None,
    correction_scope: str = "pair",
) -> ComparisonResult:
    """Compare ``models`` (first = reference) on the clean data plus a fixed design.

    ``correction_scope="pair"`` corrects across scenarios separately for each
    model-vs-reference pair; ``"all"`` corrects across every (pair, scenario) test, which
    controls the family-wise error over all pairs when comparing more than two models.
    A model that raises on a scenario is recorded as an ``error`` outcome for that pair
    (counted separately in the summary, not as a p-value); invalid scenarios are skipped
    with a reason."""
    if correction_scope not in ("pair", "all"):
        raise InvalidRunSpecError("correction_scope must be 'pair' or 'all'")
    if len(models) < 2:
        raise InvalidRunSpecError("compare_models needs at least two models")
    adapters: dict[str, BaseAdapter] = {k: wrap_model(m, task=task) for k, m in models.items()}  # type: ignore[arg-type]
    tasks = {a.capabilities.task for a in adapters.values()}
    if len(tasks) != 1:
        raise InvalidRunSpecError("all models must have the same task")
    m_def = get_metric(metric)
    names = list(adapters)
    ref = names[0]
    data = EvalData.build(X, y, clusters=clusters, name="compare")
    schema = (
        TabularSchema.infer(data.X, categorical=categorical) if isinstance(data.X, Table) else None
    )
    space = ScenarioSpace(scenarios, constraints)
    space.validate_on(data, schema)
    searcher = (GridSearch if design == "grid" else SobolSearch)(space, seed=seed)
    pts = searcher.propose(History(ndim=space.ndim), n_scenarios, n_scenarios)
    specs = [(ScenarioSpec(steps=(), seed=seed), None)]
    specs += [(space.to_scenario(space.decode(u), seed), u) for u in pts]
    # enough replicates that the smallest attainable p-value survives the correction
    family = len(specs) * (1 if correction_scope == "pair" else len(names) - 1)
    n_boot = max(
        n_boot,
        min_bootstrap_replicates(family, alpha, sides=2) if correction != "none" else n_boot,
    )
    scen_rows: list[dict[str, Any]] = []
    values: dict[str, list[float | None]] = {k: [] for k in names}
    raw_pairs: dict[str, list[dict[str, Any]]] = {f"{k} - {ref}": [] for k in names[1:]}
    for spec, u in specs:
        try:
            new, _ = apply_scenario(spec, data, schema, labelled_metrics=m_def.needs_labels)
        except InvalidScenarioError as e:
            scen_rows.append({"key": spec.key(), "description": spec.describe(), "skipped": str(e)})
            for k in names:
                values[k].append(None)
            continue
        ctxs: dict[str, MetricContext] = {}
        errors: dict[str, str] = {}
        for k, a in adapters.items():
            try:
                p = a.run(new.X, want_proba=a.capabilities.predict_proba)
            except Exception as e:  # a model failing under a scenario is a finding
                errors[k] = (
                    f"{type(e).__name__}: {str(e).strip().splitlines()[0] if str(e) else ''}"
                )
                values[k].append(None)
                continue
            ctxs[k] = MetricContext(
                task=a.capabilities.task,
                y=new.y,
                y_pred=p.y_pred,
                proba=p.proba,
                classes=a.classes_,
            )
            try:
                values[k].append(m_def(ctxs[k]))
            except MetricUnavailable:
                values[k].append(None)
        key = spec.key()
        scen_rows.append(
            {
                "key": key,
                "description": spec.describe(),
                "values": None if u is None else space.decode(u),
            }
        )
        for k in names[1:]:
            entry: dict[str, Any] = {"scenario": spec.describe(), "key": key}
            if k in errors or ref in errors:
                entry.update(
                    outcome="error",
                    errors={m: errors[m] for m in (k, ref) if m in errors},
                    p_two_sided=None,
                )
                raw_pairs[f"{k} - {ref}"].append(entry)
                continue
            try:
                # identical seed for every pair => identical resampling indices
                pr = paired_difference(
                    metric,
                    ctxs[k],
                    ctxs[ref],
                    derive_rng(seed, "cmp", key),
                    n_boot=n_boot,
                    clusters=new.clusters,
                )
                entry.update(pr.to_dict())
            except MetricUnavailable as e:
                entry.update(skipped=str(e), p_two_sided=None)
            raw_pairs[f"{k} - {ref}"].append(entry)
    summary: dict[str, dict[str, Any]] = {}
    tests = [
        (pair, i)
        for pair, rows in raw_pairs.items()
        for i, r in enumerate(rows)
        if r.get("p_two_sided") is not None
    ]
    if correction_scope == "all":
        adj_all = adjust([raw_pairs[q][i]["p_two_sided"] for q, i in tests], correction)
        adjusted = dict(zip(tests, adj_all))
    else:
        adjusted = {}
        for pair in raw_pairs:
            mine = [(q, i) for q, i in tests if q == pair]
            vals = adjust([raw_pairs[q][i]["p_two_sided"] for q, i in mine], correction)
            adjusted.update(zip(mine, vals))
    for pair, rows in raw_pairs.items():
        better = worse = 0
        for i, r in enumerate(rows):
            if (pair, i) not in adjusted:
                continue
            p_adj = float(adjusted[(pair, i)])
            r["p_adjusted"] = p_adj
            sig = bool(p_adj < alpha)
            r["significant"] = sig
            if sig:
                good = r["estimate"] > 0 if m_def.direction == "higher" else r["estimate"] < 0
                better += int(good)
                worse += int(not good)
        k_name = pair.split(" - ")[0]
        err_rows = [r for r in rows if r.get("outcome") == "error"]
        est = [r["estimate"] for r in rows if "estimate" in r]
        n_tested = sum(1 for q, _ in tests if q == pair)
        summary[pair] = {
            "significantly_better": better,
            "significantly_worse": worse,
            "not_significant": n_tested - better - worse,
            "errors_model": sum(k_name in r["errors"] for r in err_rows),
            "errors_reference": sum(ref in r["errors"] for r in err_rows),
            "mean_difference": float(np.mean(est)) if est else None,
            "correction_scope": correction_scope,
        }
    return ComparisonResult(
        metric=metric,
        direction=m_def.direction,
        reference=ref,
        models=names,
        scenarios=scen_rows,
        values=values,
        pairs=raw_pairs,
        correction=correction,
        alpha=alpha,
        n_boot=n_boot,
        summary=summary,
    )
