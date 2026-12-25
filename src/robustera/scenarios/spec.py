"""Scenario specifications, search spaces and declarative constraints.

* :class:`ScenarioSpec` — a concrete, hashable composition of operator steps plus a seed.
* :class:`ScenarioSpace` — a template whose step parameters are fixed values or ranges;
  it maps points of the unit hypercube to concrete scenarios and back.
* Constraints are *declarative* (no code strings are ever evaluated): linear inequalities
  over dimensions and forbidden boxes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from robustera.core.data import EvalData, TabularSchema
from robustera.core.errors import InvalidScenarioError
from robustera.core.rng import derive_rng
from robustera.scenarios.base import LabelPolicy, Operator, OperatorResult, ParamSpec, make_operator


def _canon(obj: Any) -> Any:
    if isinstance(obj, float):
        return float(f"{obj:.12g}")
    if isinstance(obj, Mapping):
        return {str(k): _canon(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canon(v) for v in obj]
    if isinstance(obj, np.generic):
        return _canon(obj.item())
    return obj


class StepSpec(BaseModel):
    """One operator application with concrete parameter values."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    operator: str
    config: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)


class ScenarioSpec(BaseModel):
    """A concrete scenario: ordered operator steps, a seed and a declared cost multiplier."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    steps: tuple[StepSpec, ...] = ()
    seed: int = 0
    cost: float = Field(1.0, gt=0, description="User-declared relative cost multiplier.")

    def key(self) -> str:
        """Canonical SHA-256 identifying the scenario (used for caching and replay)."""
        payload = json.dumps(_canon(self.model_dump(mode="json")), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    @property
    def is_clean(self) -> bool:
        return not self.steps

    def operators(self) -> list[Operator]:
        return [make_operator(s.operator, s.config) for s in self.steps]

    def label_policy(self) -> LabelPolicy:
        pols = [type(op).label_policy for op in self.operators()]
        if "invalidates" in pols:
            return "invalidates"
        return "resamples" if "resamples" in pols else "preserves"

    def estimated_cost(self, n_rows: int) -> float:
        """Deterministic cost estimate in model-row units: every row is predicted once
        (cost 1) plus each non-identity operator's per-row transformation cost, times the
        user-declared multiplier."""
        transform = 0.0
        for step, op in zip(self.steps, self.operators()):
            transform += op.cost(op.check_params(step.params))
        return float(n_rows) * (1.0 + transform) * self.cost

    def describe(self) -> str:
        if not self.steps:
            return "clean"
        parts = []
        for s in self.steps:
            p = ", ".join(f"{k}={_fmt(v)}" for k, v in s.params.items())
            parts.append(f"{s.operator}({p})")
        return " ∘ ".join(parts)


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def apply_scenario(
    spec: ScenarioSpec,
    data: EvalData,
    schema: TabularSchema | None,
    *,
    labelled_metrics: bool = True,
) -> tuple[EvalData, list[dict[str, Any]]]:
    """Apply all steps of ``spec`` to ``data``; returns new data and per-step evidence.

    Raises :class:`InvalidScenarioError` for contract violations, including label-invalidating
    operators when labelled metrics are requested.
    """
    ops = spec.operators()
    if labelled_metrics and any(type(op).label_policy == "invalidates" for op in ops):
        raise InvalidScenarioError(
            "scenario contains a label-invalidating operator; labelled metrics would be "
            "meaningless (use an unlabelled diagnostic run or a separate labelled dataset)"
        )
    current = data
    evidence: list[dict[str, Any]] = []
    for i, (step, op) in enumerate(zip(spec.steps, ops)):
        values = op.check_params(step.params)
        op.validate_schema(schema, current)
        rng = derive_rng(spec.seed, "step", i, op.name)
        if op.is_identity(values):
            res = OperatorResult(realised_severity=0.0)
        else:
            current, res = op.apply(current, values, rng, schema)
        evidence.append(
            {"operator": op.name, "params": _canon(values), **res.model_dump(mode="json")}
        )
    return current, evidence


# ---------------------------------------------------------------------------- space
class RangeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] | None = None
    log: bool = False

    @model_validator(mode="after")
    def _check(self) -> RangeSpec:
        if self.choices is None and (self.low is None or self.high is None):
            raise ValueError("range needs low/high or choices")
        if self.choices is None and self.low is not None and self.high is not None:
            if self.low >= self.high:
                raise ValueError("range low must be < high")
            if self.log and self.low <= 0:
                raise ValueError("log ranges need low > 0")
        return self


def _parse_param(v: Any) -> Any:
    """``[lo, hi]`` -> RangeSpec; ``{"choices": [...]}`` / ``{"low":..}`` -> RangeSpec."""
    if isinstance(v, RangeSpec):
        return v
    if (
        isinstance(v, (list, tuple))
        and len(v) == 2
        and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
    ):
        return RangeSpec(low=float(v[0]), high=float(v[1]))
    if isinstance(v, Mapping) and ({"low", "high"} <= set(v) or "choices" in v):
        return RangeSpec(**v)
    return v


class StepTemplate(BaseModel):
    """An operator step whose parameters may be ranges (searched) or fixed values."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    operator: str
    name: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("params", mode="before")
    @classmethod
    def _ranges(cls, v: Any) -> Any:
        if not isinstance(v, Mapping):
            raise ValueError("params must be a mapping")
        return {str(k): _parse_param(x) for k, x in v.items()}


class Dimension(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    step: int
    param: str
    kind: Literal["float", "int", "categorical"]
    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] | None = None
    log: bool = False
    identity: Any = None
    increasing: bool = True

    def decode(self, u: float) -> Any:
        u = float(min(max(u, 0.0), 1.0))
        if self.kind == "categorical":
            assert self.choices is not None
            k = len(self.choices)
            return self.choices[min(int(u * k), k - 1)]
        assert self.low is not None and self.high is not None
        if self.log:
            v = float(np.exp(np.log(self.low) + u * (np.log(self.high) - np.log(self.low))))
        else:
            v = self.low + u * (self.high - self.low)
        if self.kind == "int":
            return int(round(v))
        return float(v)

    def encode(self, v: Any) -> float:
        if self.kind == "categorical":
            assert self.choices is not None
            if v not in self.choices:
                raise InvalidScenarioError(f"{self.name}: {v!r} not in {list(self.choices)}")
            return (self.choices.index(v) + 0.5) / len(self.choices)
        assert self.low is not None and self.high is not None
        v = float(v)
        if self.log:
            return float((np.log(v) - np.log(self.low)) / (np.log(self.high) - np.log(self.low)))
        return float((v - self.low) / (self.high - self.low))

    def mildest(self) -> Any:
        """Least severe value inside the searched range (anchor for shrinking)."""
        if self.kind == "categorical":
            assert self.choices is not None
            return self.identity if self.identity in self.choices else self.choices[0]
        assert self.low is not None and self.high is not None
        if self.identity is not None and self.low <= float(self.identity) <= self.high:
            return self.identity
        return self.low if self.increasing else self.high


class LinearConstraint(BaseModel):
    """``lower <= sum_k coef_k * value_k <= upper`` over numeric dimensions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["linear"] = "linear"
    coefficients: dict[str, float]
    lower: float | None = None
    upper: float | None = None

    def satisfied(self, values: Mapping[str, Any]) -> bool:
        s = sum(c * float(values[d]) for d, c in self.coefficients.items())
        if self.lower is not None and s < self.lower - 1e-12:
            return False
        return not (self.upper is not None and s > self.upper + 1e-12)


class ForbiddenRegion(BaseModel):
    """A forbidden combination: invalid when **all** conditions hold.

    Numeric conditions are ``[lo, hi]`` intervals, categorical ones are lists of values.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: Literal["forbid"] = "forbid"
    when: dict[str, Any]
    reason: str = ""

    def satisfied(self, values: Mapping[str, Any]) -> bool:
        for d, cond in self.when.items():
            v = values[d]
            if isinstance(cond, Mapping) and "choices" in cond:
                if v not in cond["choices"]:
                    return True
            elif (
                isinstance(cond, (list, tuple))
                and len(cond) == 2
                and all(isinstance(c, (int, float)) for c in cond)
                and not isinstance(v, str)
            ):
                if not (cond[0] <= float(v) <= cond[1]):
                    return True
            elif isinstance(cond, (list, tuple)):
                if v not in cond:
                    return True
            elif v != cond:
                return True
        return False


Constraint = LinearConstraint | ForbiddenRegion


def parse_constraint(c: Any) -> Constraint:
    if isinstance(c, (LinearConstraint, ForbiddenRegion)):
        return c
    if not isinstance(c, Mapping) or c.get("type") not in ("linear", "forbid"):
        raise InvalidScenarioError(
            f"constraint must be a mapping with type 'linear' or 'forbid', got {c!r}"
        )
    return LinearConstraint(**c) if c["type"] == "linear" else ForbiddenRegion(**c)


class ScenarioSpace:
    """Map between the unit hypercube and concrete :class:`ScenarioSpec` objects."""

    def __init__(
        self,
        steps: Sequence[StepTemplate | Mapping[str, Any]],
        constraints: Sequence[Constraint | Mapping[str, Any]] = (),
        cost: float = 1.0,
    ) -> None:
        if not steps:
            raise InvalidScenarioError("a scenario space needs at least one step")
        self.steps = [s if isinstance(s, StepTemplate) else StepTemplate(**s) for s in steps]
        self.cost = float(cost)
        self._ops: list[Operator] = [make_operator(s.operator, s.config) for s in self.steps]
        aliases: list[str] = []
        for s in self.steps:
            base = s.name or s.operator
            alias = base
            k = 2
            while alias in aliases:
                alias = f"{base}{k}"
                k += 1
            aliases.append(alias)
        self.aliases = aliases
        dims: list[Dimension] = []
        for i, (s, op) in enumerate(zip(self.steps, self._ops)):
            specs = {p.name: p for p in op.params()}
            unknown = set(s.params) - set(specs)
            if unknown:
                raise InvalidScenarioError(
                    f"step {aliases[i]!r}: operator {op.name!r} has no parameters {sorted(unknown)}"
                )
            for pname, v in s.params.items():
                ps: ParamSpec = specs[pname]
                if isinstance(v, RangeSpec):
                    dims.append(self._dimension(aliases[i], i, ps, v))
                else:
                    ps.check(v, op.name)
        if not dims:
            raise InvalidScenarioError("the scenario space has no searchable (range) parameters")
        self.dimensions = dims
        names = [d.name for d in dims]
        self.constraints = [parse_constraint(c) for c in constraints]
        for c in self.constraints:
            keys = c.coefficients if isinstance(c, LinearConstraint) else c.when
            bad = set(keys) - set(names)
            if bad:
                raise InvalidScenarioError(
                    f"constraint references unknown dimensions {sorted(bad)}"
                )
            if isinstance(c, LinearConstraint):
                for d in keys:
                    if self.dim(d).kind == "categorical":
                        raise InvalidScenarioError("linear constraints need numeric dimensions")

    @staticmethod
    def _dimension(alias: str, i: int, ps: ParamSpec, r: RangeSpec) -> Dimension:
        name = f"{alias}.{ps.name}"
        if ps.kind == "categorical":
            choices = r.choices if r.choices is not None else ps.choices
            assert choices is not None
            for c in choices:
                ps.check(c, alias)
            return Dimension(
                name=name,
                step=i,
                param=ps.name,
                kind="categorical",
                choices=tuple(choices),
                identity=ps.identity,
                increasing=ps.increasing,
            )
        if r.choices is not None:
            raise InvalidScenarioError(f"{name}: numeric parameter given choices")
        ps.check(r.low, alias)
        ps.check(r.high, alias)
        return Dimension(
            name=name,
            step=i,
            param=ps.name,
            kind=ps.kind,
            low=r.low,
            high=r.high,
            log=r.log,
            identity=ps.identity,
            increasing=ps.increasing,
        )

    # ------------------------------------------------------------------ properties
    @property
    def ndim(self) -> int:
        return len(self.dimensions)

    @cached_property
    def is_continuous(self) -> bool:
        return all(d.kind != "categorical" for d in self.dimensions)

    def dim(self, name: str) -> Dimension:
        for d in self.dimensions:
            if d.name == name:
                return d
        raise KeyError(name)

    @property
    def names(self) -> list[str]:
        return [d.name for d in self.dimensions]

    # ------------------------------------------------------------------ mapping
    def decode(self, u: np.ndarray) -> dict[str, Any]:
        u = np.asarray(u, dtype=float).ravel()
        if u.shape != (self.ndim,):
            raise ValueError(f"expected point of dimension {self.ndim}")
        return {d.name: d.decode(x) for d, x in zip(self.dimensions, u)}

    def encode(self, values: Mapping[str, Any]) -> np.ndarray:
        return np.array([d.encode(values[d.name]) for d in self.dimensions])

    def snap(self, u: np.ndarray) -> np.ndarray:
        """Round a unit-cube point to the representable grid (ints/categories)."""
        return self.encode(self.decode(u))

    def snap_many(self, U: np.ndarray) -> np.ndarray:
        """Vectorised :meth:`snap` for a batch of points."""
        U = np.clip(np.atleast_2d(np.asarray(U, dtype=float)), 0.0, 1.0).copy()
        for j, d in enumerate(self.dimensions):
            if d.kind == "categorical":
                assert d.choices is not None
                k = len(d.choices)
                U[:, j] = (np.minimum((U[:, j] * k).astype(int), k - 1) + 0.5) / k
            elif d.kind == "int" or d.log:
                U[:, j] = [d.encode(d.decode(x)) for x in U[:, j]]
        return U

    def is_valid(self, values: Mapping[str, Any]) -> bool:
        return all(c.satisfied(values) for c in self.constraints)

    def valid_mask(self, U: np.ndarray) -> np.ndarray:
        U = np.atleast_2d(U)
        if not self.constraints:
            return np.ones(len(U), dtype=bool)
        return np.array([self.is_valid(self.decode(u)) for u in U], dtype=bool)

    def to_scenario(self, values: Mapping[str, Any], seed: int) -> ScenarioSpec:
        if not self.is_valid(values):
            raise InvalidScenarioError(f"scenario violates constraints: {dict(values)}")
        steps = []
        for i, s in enumerate(self.steps):
            params = {k: v for k, v in s.params.items() if not isinstance(v, RangeSpec)}
            for d in self.dimensions:
                if d.step == i:
                    params[d.param] = values[d.name]
            steps.append(StepSpec(operator=s.operator, config=dict(s.config), params=params))
        return ScenarioSpec(steps=tuple(steps), seed=int(seed), cost=self.cost)

    def mildest(self) -> dict[str, Any]:
        return {d.name: d.mildest() for d in self.dimensions}

    def severity(self, values: Mapping[str, Any]) -> float:
        """Normalised distance from the mildest point (0 = mildest, 1 = all dims at extreme)."""
        tot = 0.0
        anchor = self.mildest()
        for d in self.dimensions:
            if d.kind == "categorical":
                tot += float(values[d.name] != anchor[d.name])
            else:
                tot += abs(d.encode(values[d.name]) - d.encode(anchor[d.name]))
        return tot / self.ndim

    def validate_on(self, data: EvalData, schema: TabularSchema | None) -> None:
        """Check static operator configs against the data before any evaluation."""
        for op in self._ops:
            op.validate_schema(schema, data)

    def describe(self) -> dict[str, Any]:
        return {
            "steps": [s.model_dump(mode="json") for s in self.steps],
            "dimensions": [d.model_dump(mode="json") for d in self.dimensions],
            "constraints": [c.model_dump(mode="json") for c in self.constraints],
            "cost": self.cost,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ScenarioSpace:
        return cls(steps=d["steps"], constraints=d.get("constraints", ()), cost=d.get("cost", 1.0))
