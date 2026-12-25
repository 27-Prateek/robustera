"""Versioned JSON report schema (Pydantic models; exported as JSON Schema)."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from robustera.core.runspec import SCHEMA_VERSION


class _Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class RecordModel(_Open):
    index: int
    phase: str
    split: str
    key: str
    scenario: dict[str, Any]
    description: str
    values: dict[str, Any]
    u: list[float] | None
    status: Literal["pass", "fail", "uncertain", "error", "invalid", "skipped"]
    metrics: dict[str, float | None]
    skipped: dict[str, str]
    margin: float | None
    margin_se: float | None
    margin_lower: float | None
    margin_upper: float | None
    failed: bool | None
    evidence: list[dict[str, Any]]
    n_rows: int
    predictions: int
    cached: bool


class SummaryModel(_Open):
    decision: Literal["pass", "fail", "inconclusive", "invalid"]
    reasons: list[str]
    evaluations: int
    predictions: int
    observed_failures: int
    significant_failures: int
    failure_regions: int
    confirmed_failures: int | None


class AtlasModel(_Open):
    dimensions: list[str]
    n_observed: int
    n_failed: int
    regions: list[dict[str, Any]]
    predicted: dict[str, Any] | None
    curves: dict[str, Any]


class ManifestModel(_Open):
    schema_version: str
    robustera_version: str
    run_spec: dict[str, Any]
    environment: dict[str, Any]
    data: dict[str, dict[str, Any]]
    model: dict[str, Any]
    space: dict[str, Any]
    budget: dict[str, Any]
    evaluation_keys: list[list[str]]


class ReportDocument(_Open):
    schema_version: str
    summary: SummaryModel
    decision: Literal["pass", "fail", "inconclusive", "invalid"]
    reasons: list[str]
    baseline: RecordModel
    atlas: AtlasModel
    confirmation: dict[str, Any] | None
    shrink: list[dict[str, Any]]
    shifts: dict[str, Any]
    subgroups: dict[str, Any]
    records: list[RecordModel]
    manifest: ManifestModel


def json_schema() -> dict[str, Any]:
    s = ReportDocument.model_json_schema()
    s["$id"] = f"urn:robustera:schema:report:{SCHEMA_VERSION}"  # no hosted copy is claimed
    s["title"] = f"Robustera report v{SCHEMA_VERSION}"
    return s


def validate_report(doc: dict[str, Any] | str) -> ReportDocument:
    """Validate a report (dict or JSON string); raises ``pydantic.ValidationError``."""
    if isinstance(doc, str):
        doc = json.loads(doc)
    return ReportDocument.model_validate(doc)
