"""Run results: the in-memory evidence bundle and its exports."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from robustera.core.atlas import FailureAtlas
from robustera.core.evaluator import EvaluationRecord

if TYPE_CHECKING:
    from robustera.core.runspec import RunSpec


# "inconclusive": in-envelope failures were observed but could not all be confirmed within
# the confirmation budget. It is not a pass, so it maps to the failing exit code.
EXIT_CODES = {"pass": 0, "fail": 1, "inconclusive": 1, "invalid": 2}


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


@dataclass
class RunResult:
    spec: RunSpec
    manifest: dict[str, Any]
    records: list[EvaluationRecord]
    baseline: EvaluationRecord
    atlas: FailureAtlas
    confirmation: dict[str, Any] | None
    shrink: list[dict[str, Any]] = field(default_factory=list)
    shifts: dict[str, Any] = field(default_factory=dict)
    subgroups: dict[str, Any] = field(default_factory=dict)
    decision: str = "pass"
    reasons: list[str] = field(default_factory=list)
    seconds: float = 0.0

    # ------------------------------------------------------------------ summaries
    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.decision]

    @property
    def passed(self) -> bool:
        return self.decision == "pass"

    def search_records(self) -> list[EvaluationRecord]:
        return [r for r in self.records if r.split == "search" and r.u is not None]

    def summary(self) -> dict[str, Any]:
        recs = self.search_records()
        conf = self.confirmation
        return {
            "decision": self.decision,
            "reasons": self.reasons,
            "gates": [g.model_dump(mode="json") for g in self.spec.gates],
            "baseline_search": self.baseline.metrics,
            "baseline_confirm": None if conf is None else conf["baseline"]["metrics"],
            "evaluations": self.manifest["budget"]["evaluations"],
            "confirm_evaluations": self.manifest["budget"]["confirm_evaluations"],
            "predictions": self.manifest["budget"]["predictions"],
            "observed_failures": sum(1 for r in recs if r.failed),
            "significant_failures": sum(1 for r in recs if r.status == "fail"),
            "model_errors": sum(1 for r in recs if r.status == "error"),
            "failure_regions": len(self.atlas.regions),
            "confirmed_failures": None if conf is None else conf["n_confirmed"],
            "confirmation_family": None if conf is None else conf["family_size"],
            "stop_reason": self.manifest["searcher"]["stop_reason"]
            or self.manifest["budget"]["stop_reason"],
            "seconds": round(self.seconds, 3),
        }

    def to_dict(self) -> dict[str, Any]:
        return _clean(
            {
                "schema_version": self.spec.schema_version,
                "summary": self.summary(),
                "decision": self.decision,
                "reasons": self.reasons,
                "baseline": self.baseline.to_dict(),
                "atlas": self.atlas.to_dict(),
                "confirmation": self.confirmation,
                "shrink": self.shrink,
                "shifts": self.shifts,
                "subgroups": self.subgroups,
                "records": [r.to_dict() for r in self.records],
                "manifest": self.manifest,
            }
        )

    # ------------------------------------------------------------------ exports
    def export(self, path: str | Path, **kwargs: Any) -> Path:
        """Export by file extension: .html .json .csv .tex .svg .pdf, or a directory
        (no suffix) receiving the full evidence bundle."""
        from robustera.reporting import export as _export

        return _export(self, Path(path), **kwargs)

    def save(self, directory: str | Path) -> Path:
        """Write the complete replayable evidence bundle into ``directory``."""
        from robustera.reporting import save_bundle

        return save_bundle(self, Path(directory))

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)

    def _repr_html_(self) -> str:  # Jupyter display
        from robustera.reporting.html import render_html

        return render_html(self, standalone=False)

    def __repr__(self) -> str:
        s = self.summary()
        return (
            f"RunResult(decision={s['decision']!r}, evaluations={s['evaluations']}, "
            f"observed_failures={s['observed_failures']}, "
            f"confirmed_failures={s['confirmed_failures']})"
        )
