"""Batched, budgeted, cached evaluation of a single scenario.

The evaluator turns a :class:`~robustera.scenarios.ScenarioSpec` into an
:class:`EvaluationRecord`: it applies the scenario, predicts in batches, computes all
requested metrics (skipping unavailable ones with a reason), computes gate margins
``g(s)`` and a bootstrap uncertainty for the combined margin, and classifies the outcome.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from robustera.adapters.base import BaseAdapter
from robustera.core.budget import BudgetTracker
from robustera.core.data import EvalData, TabularSchema
from robustera.core.errors import (
    AdapterError,
    InvalidRunSpecError,
    InvalidScenarioError,
    MetricUnavailable,
)
from robustera.core.rng import derive_rng
from robustera.metrics.registry import MetricContext, compute_metrics, get_metric
from robustera.scenarios.spec import ScenarioSpec, apply_scenario
from robustera.stats.bootstrap import bootstrap_statistic

Status = Literal["pass", "fail", "uncertain", "error", "invalid", "skipped"]


def _short_error(e: BaseException, limit: int = 200) -> str:
    """First line of an exception message, truncated. Model libraries sometimes quote
    input values in error messages; reports keep only this short form."""
    text = str(e).strip()
    line = text.splitlines()[0] if text else ""
    return line if len(line) <= limit else line[: limit - 1] + "…"


class Gate(BaseModel):
    """A release gate: ``metric`` must stay on the good side of ``threshold``.

    The margin is ``g = M - threshold`` for higher-is-better metrics and
    ``g = threshold - M`` otherwise, so ``g < 0`` always means failure. With several gates
    the combined margin is ``min_k g_k / scale_k`` — ``scale`` makes margins of different
    metrics commensurable and must be chosen deliberately (default ``|threshold|``, or 1).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: str
    threshold: float
    scale: float | None = Field(None, gt=0)

    @model_validator(mode="after")
    def _check(self) -> Gate:
        get_metric(self.metric)  # raises if unknown
        return self

    @property
    def direction(self) -> str:
        return get_metric(self.metric).direction

    @property
    def effective_scale(self) -> float:
        if self.scale is not None:
            return float(self.scale)
        return abs(self.threshold) if self.threshold != 0 else 1.0

    def margin(self, value: float) -> float:
        return value - self.threshold if self.direction == "higher" else self.threshold - value

    def worst_margin(self) -> float | None:
        w = get_metric(self.metric).worst
        return None if w is None else self.margin(w)


def combined_margin(gates: list[Gate], values: dict[str, float]) -> float:
    if len(gates) == 1:
        g = gates[0]
        return g.margin(values[g.metric])
    return min(g.margin(values[g.metric]) / g.effective_scale for g in gates)


@dataclass
class EvaluationRecord:
    index: int
    phase: str
    split: str
    key: str
    scenario: dict[str, Any]
    description: str
    values: dict[str, Any]
    u: list[float] | None
    status: Status
    metrics: dict[str, float | None] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    margin: float | None = None
    margin_se: float | None = None
    margin_lower: float | None = None
    margin_upper: float | None = None
    gate_margins: dict[str, float | None] = field(default_factory=dict)
    failed: bool | None = None
    evidence: list[dict[str, Any]] = field(default_factory=list)
    n_rows: int = 0
    predictions: int = 0
    seconds_transform: float = 0.0
    seconds_predict: float = 0.0
    latency_ms_per_row: float | None = None
    throughput_rows_per_s: float | None = None
    peak_memory_mb: float | None = None
    cached: bool = False
    error: str | None = None
    severity: float | None = None
    prediction_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EvaluationRecord:
        return cls(**d)


def _prediction_hash(y_pred: np.ndarray, proba: np.ndarray | None) -> str:
    import hashlib

    h = hashlib.sha256()
    yp = np.asarray(y_pred)
    if yp.dtype.kind in "biuf":
        h.update(np.ascontiguousarray(yp, dtype="<f8").tobytes())
    else:
        h.update("\x1f".join(map(str, yp.tolist())).encode())
    if proba is not None:
        # rounded so the hash is robust to last-ulp BLAS differences across machines
        h.update(np.ascontiguousarray(np.round(proba, 10), dtype="<f8").tobytes())
    return h.hexdigest()


def is_failure(r: EvaluationRecord) -> bool:
    """A model error is a failure even when its margin is undefined (unbounded metrics)."""
    return r.status == "error" or (r.margin is not None and r.margin < 0)


def error_sentinel(margins: Any) -> float:
    """Surrogate value for a model error whose margin is undefined: clearly below every
    observed margin (min(observed, 0) - 3 * spread), so search treats it as a failure."""
    g = np.asarray([m for m in margins if m is not None and np.isfinite(m)], dtype=float)
    if g.size == 0:
        return -1.0
    spread = float(np.std(g)) if g.size > 1 else abs(float(g[0]))
    return float(min(g.min(), 0.0) - 3.0 * max(spread, 1e-3))


class Evaluator:
    """Evaluate scenarios for one model on one or more data splits."""

    def __init__(
        self,
        adapter: BaseAdapter,
        gates: list[Gate],
        metrics: list[str],
        *,
        schema: TabularSchema | None = None,
        seed: int = 0,
        n_boot: int = 200,
        level: float = 0.95,
        block_size: int | None = None,
        track_memory: bool = False,
    ) -> None:
        if not gates:
            raise InvalidRunSpecError("at least one gate is required")
        self.adapter = adapter
        self.gates = gates
        names = list(dict.fromkeys([*metrics, *(g.metric for g in gates)]))
        self.metrics = names
        self.schema = schema
        self.seed = seed
        self.n_boot = n_boot
        self.level = level
        self.block_size = block_size
        self.track_memory = track_memory
        self._cache: dict[tuple[str, str, str], EvaluationRecord] = {}
        self._fingerprints: dict[int, tuple[EvalData, str]] = {}
        self._counter = 0
        self._resumed: dict[tuple[str, str, str], EvaluationRecord] = {}
        task = adapter.capabilities.task
        for g in gates:
            m = get_metric(g.metric)
            if m.task not in ("any", task):
                raise InvalidRunSpecError(f"gate metric {g.metric!r} is not a {task} metric")
            if m.needs_proba and not adapter.capabilities.predict_proba:
                raise InvalidRunSpecError(
                    f"gate metric {g.metric!r} needs predict_proba, which the model lacks"
                )

    @property
    def needs_labels(self) -> bool:
        return any(get_metric(g.metric).needs_labels for g in self.gates)

    def preload(self, records: list[EvaluationRecord], data_by_split: dict[str, EvalData]) -> int:
        """Load checkpointed records for resumption; returns the number loaded."""
        n = 0
        for r in records:
            d = data_by_split.get(r.split)
            if d is None or r.status in ("skipped",) or r.phase.startswith("confirm"):
                continue
            nb = str(self.n_boot)
            self._resumed[(r.key, self.data_fingerprint(d), nb)] = r
            n += 1
        return n

    def data_fingerprint(self, data: EvalData) -> str:
        """Memoised data fingerprint (splits are immutable for the duration of a run)."""
        hit = self._fingerprints.get(id(data))
        if hit is not None and hit[0] is data:
            return hit[1]
        fp = data.fingerprint()
        self._fingerprints[id(data)] = (data, fp)
        return fp

    def _context(
        self, data: EvalData, y_pred: np.ndarray, proba: np.ndarray | None
    ) -> MetricContext:
        return MetricContext(
            task=self.adapter.capabilities.task,
            y=data.y,
            y_pred=y_pred,
            proba=proba,
            classes=self.adapter.classes_,
        )

    def margin_bootstrap(
        self, ctx: MetricContext, clusters: np.ndarray | None, key: str, n_boot: int | None = None
    ) -> Any:
        gates = self.gates
        metric_defs = {g.metric: get_metric(g.metric) for g in gates}

        def stat(idx: np.ndarray) -> float:
            sub = ctx.subset(idx)
            vals = {n: m(sub) for n, m in metric_defs.items()}
            return combined_margin(gates, vals)

        rng = derive_rng(self.seed, "bootstrap", key)
        return bootstrap_statistic(
            stat,
            len(ctx.y_pred),
            rng,
            n_boot=n_boot or self.n_boot,
            level=self.level,
            clusters=clusters,
            block_size=self.block_size,
        )

    def gate_bootstraps(
        self, ctx: MetricContext, clusters: np.ndarray | None, key: str, n_boot: int | None = None
    ) -> dict[str, Any]:
        """One bootstrap per gate (its own margin), for per-gate confirmation tests.

        With several gates, testing the combined margin ``min_k g_k`` is anti-conservative:
        the minimum of noisy margins is biased low. Each gate is therefore tested on its own
        and the scenario's p-value Bonferroni-combines them."""
        out: dict[str, Any] = {}
        for g in self.gates:
            m = get_metric(g.metric)

            def stat(idx: np.ndarray, g: Gate = g, m: Any = m) -> float:
                return g.margin(m(ctx.subset(idx)))

            out[g.metric] = bootstrap_statistic(
                stat,
                len(ctx.y_pred),
                derive_rng(self.seed, "bootstrap", key, "gate", g.metric),
                n_boot=n_boot or self.n_boot,
                level=self.level,
                clusters=clusters,
                block_size=self.block_size,
            )
        return out

    def evaluate(
        self,
        spec: ScenarioSpec,
        data: EvalData,
        *,
        phase: str,
        tracker: BudgetTracker | None = None,
        values: dict[str, Any] | None = None,
        u: np.ndarray | None = None,
        confirmation: bool = False,
        severity: float | None = None,
        n_boot: int | None = None,
        keep: dict[str, Any] | None = None,
    ) -> EvaluationRecord:
        """Evaluate one scenario. ``keep`` (if given) receives predictions and context."""
        if self.needs_labels and data.y is None:
            raise InvalidRunSpecError(f"split {data.name!r} has no labels but gates need them")
        key = spec.key()
        cache_key = (key, self.data_fingerprint(data), str(n_boot or self.n_boot))
        idx = self._counter
        self._counter += 1
        base: dict[str, Any] = {
            "index": idx,
            "phase": phase,
            "split": data.name,
            "key": key,
            "scenario": spec.model_dump(mode="json"),
            "description": spec.describe(),
            "values": dict(values or {}),
            "u": None if u is None else [float(x) for x in u],
            "severity": severity,
        }
        if cache_key in self._resumed and keep is None:
            # checkpoint resume: reuse the stored result but charge the budget as the
            # original run did, so the (deterministic) search trajectory is identical
            old = self._resumed.pop(cache_key)
            if tracker is not None and not tracker.try_charge(
                old.n_rows or data.n_rows, confirmation=confirmation
            ):
                return EvaluationRecord(
                    **base, status="skipped", error=f"budget exhausted: {tracker.stop_reason}"
                )
            d = old.to_dict()
            d.update(base)
            rec_r = EvaluationRecord.from_dict(d)
            self._cache[cache_key] = rec_r
            return rec_r
        if cache_key in self._cache and keep is None:
            hit = self._cache[cache_key]
            if tracker is not None:
                tracker.cache_hits += 1
            d = hit.to_dict()
            d.update(base)
            d["cached"] = True
            return EvaluationRecord.from_dict(d)
        n_pred = data.n_rows  # operators preserve the row count (resampling keeps n)
        if tracker is not None and not tracker.try_charge(n_pred, confirmation=confirmation):
            return EvaluationRecord(
                **base, status="skipped", error=f"budget exhausted: {tracker.stop_reason}"
            )
        # never stop tracing that a caller started
        own_trace = self.track_memory and not tracemalloc.is_tracing()
        if self.track_memory:
            if own_trace:
                tracemalloc.start()
            else:
                tracemalloc.reset_peak()
        t0 = time.perf_counter()
        try:
            new, evidence = apply_scenario(
                spec, data, self.schema, labelled_metrics=self.needs_labels
            )
        except InvalidScenarioError as e:
            if own_trace:
                tracemalloc.stop()
            if tracker is not None:
                tracker.refund(n_pred, confirmation=confirmation)  # invalid: not charged
            return EvaluationRecord(**base, status="invalid", error=str(e))
        t1 = time.perf_counter()
        if tracker is not None and new.n_rows != n_pred:
            tracker.predictions += new.n_rows - n_pred
        rec = EvaluationRecord(
            **base,
            status="pass",
            evidence=evidence,
            n_rows=new.n_rows,
            predictions=new.n_rows,
            seconds_transform=t1 - t0,
        )
        try:
            preds = self.adapter.run(new.X, want_proba=self.adapter.capabilities.predict_proba)
        except AdapterError as e:
            rec.status, rec.error = "error", f"AdapterError: {_short_error(e)}"
        except Exception as e:
            rec.status, rec.error = "error", f"{type(e).__name__}: {_short_error(e)}"
        if self.track_memory:
            _, peak = tracemalloc.get_traced_memory()
            if own_trace:
                tracemalloc.stop()
            rec.peak_memory_mb = peak / 2**20
        if rec.status == "error":
            rec.seconds_predict = time.perf_counter() - t1
            worst = [g.worst_margin() for g in self.gates]
            known = [w for w in worst if w is not None]
            if len(known) == len(worst):
                rec.margin = (
                    known[0]
                    if len(self.gates) == 1
                    else min(w / g.effective_scale for w, g in zip(known, self.gates))
                )
            rec.failed = True
            self._cache[cache_key] = rec
            return rec
        rec.seconds_predict = preds.seconds
        rec.latency_ms_per_row = preds.latency_ms_per_row
        rec.throughput_rows_per_s = preds.throughput if np.isfinite(preds.throughput) else None
        rec.prediction_hash = _prediction_hash(preds.y_pred, preds.proba)
        ctx = self._context(new, preds.y_pred, preds.proba)
        mv = compute_metrics(self.metrics, ctx)
        rec.metrics = {k: v.value for k, v in mv.items()}
        rec.skipped = {k: v.skipped for k, v in mv.items() if v.skipped}
        gate_vals = {g.metric: mv[g.metric].value for g in self.gates}
        rec.gate_margins = {
            g.metric: (None if gate_vals[g.metric] is None else g.margin(gate_vals[g.metric]))  # type: ignore[arg-type]
            for g in self.gates
        }
        if any(v is None for v in gate_vals.values()):
            rec.status = "invalid"
            rec.error = "gate metric unavailable: " + "; ".join(
                f"{g.metric}: {mv[g.metric].skipped}"
                for g in self.gates
                if gate_vals[g.metric] is None
            )
            self._cache[cache_key] = rec
            return rec
        rec.margin = combined_margin(self.gates, gate_vals)  # type: ignore[arg-type]
        rec.failed = rec.margin < 0
        try:
            br = self.margin_bootstrap(ctx, new.clusters, key, n_boot)
            rec.margin_se, rec.margin_lower, rec.margin_upper = br.se, br.lower, br.upper
            if br.upper < 0:
                rec.status = "fail"
            elif br.lower > 0:
                rec.status = "pass"
            else:
                rec.status = "uncertain"
            if keep is not None:
                keep["bootstrap"] = br
                if phase == "confirm" and len(self.gates) > 1:
                    keep["gate_bootstraps"] = self.gate_bootstraps(ctx, new.clusters, key, n_boot)
        except MetricUnavailable as e:
            # no interval, so neither side is significant; ``failed``
            # still records the point estimate
            rec.status = "uncertain"
            rec.skipped["margin_ci"] = str(e)
        if keep is not None:
            keep.update(ctx=ctx, data=new, predictions=preds)
        self._cache[cache_key] = rec
        return rec
