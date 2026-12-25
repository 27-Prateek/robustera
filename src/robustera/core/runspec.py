"""Validated run specification (the single source of truth for a run)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from robustera.core.budget import Budget
from robustera.core.evaluator import Gate
from robustera.metrics.registry import get_metric

SCHEMA_VERSION = "1.1"  # 1.1: FeatureSpec.scale; envelope probe phases; per-gate confirmation


class SearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["afbd", "lse", "sobol", "random", "grid"] = "afbd"
    options: dict[str, Any] = Field(default_factory=dict)
    seed: int | None = Field(
        None,
        description="Searcher seed (default: the run seed). Varying it with a fixed run seed "
        "keeps the perturbation realisations fixed and varies only the search.",
    )


class ConfirmConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alpha: float = Field(0.05, gt=0, lt=1)
    correction: Literal["holm", "bh", "none"] = "holm"
    n_boot: int = Field(1000, ge=100)
    max_scenarios: int | None = Field(None, ge=1)
    include_shrunk: bool = True


class SpaceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    steps: list[dict[str, Any]]
    constraints: list[dict[str, Any]] = Field(default_factory=list)
    cost: float = Field(1.0, gt=0)


class RunSpec(BaseModel):
    """Everything that determines a run, except the model and data themselves."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    task: Literal["classification", "regression"]
    gates: list[Gate]
    metrics: list[str] | None = None
    space: SpaceConfig
    budget: Budget = Field(default_factory=Budget)
    search: SearchConfig = Field(default_factory=SearchConfig)
    confirm: ConfirmConfig = Field(default_factory=ConfirmConfig)
    seed: int = Field(0, ge=0)
    n_boot: int = Field(200, ge=20, description="Bootstrap replicates per search evaluation.")
    level: float = Field(0.95, gt=0.5, lt=1)
    sweep_points: int = Field(
        5, ge=0, le=50, description="One-dimensional stress-curve points per dimension."
    )
    shrink_targets: int = Field(3, ge=0)
    envelope: dict[str, Any] | None = Field(
        None,
        description="Operating envelope {dimension: [lo, hi] | [choices]} in which the "
        "model is required to pass; confirmed failures inside it fail the run.",
    )
    min_subgroup_support: int = Field(30, ge=1)
    block_size: int | None = Field(None, ge=2)
    track_memory: bool = False
    categorical: list[str] | None = None
    immutable: list[str] | None = None
    surrogate: Literal["auto", "gp", "forest"] = "auto"
    cost_source: Literal["estimated", "measured"] = Field(
        "estimated",
        description="Cost signal for cost-aware search: deterministic operator "
        "estimates (reproducible) or measured wall-clock time.",
    )
    atlas_alpha: float = Field(0.05, gt=0, lt=0.5)

    @field_validator("metrics")
    @classmethod
    def _known(cls, v: list[str] | None) -> list[str] | None:
        if v is not None:
            for m in v:
                get_metric(m)
        return v

    @model_validator(mode="after")
    def _consistent(self) -> RunSpec:
        for g in self.gates:
            m = get_metric(g.metric)
            if m.task not in ("any", self.task):
                raise ValueError(f"gate metric {g.metric!r} does not apply to task {self.task!r}")
        if len(self.gates) > 1 and any(g.scale is None for g in self.gates):
            raise ValueError(
                "with several gates every gate needs an explicit 'scale' so that margins are "
                "normalised deliberately before taking their minimum"
            )
        return self
