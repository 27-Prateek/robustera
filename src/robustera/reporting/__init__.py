"""Report exports: JSON, CSV, HTML, LaTeX, SVG/PDF figures and the replay bundle."""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robustera.core.errors import RobusteraWarning
from robustera.reporting.html import render_html
from robustera.reporting.schema import json_schema, validate_report
from robustera.reporting.tables import latex_tables, records_csv

if TYPE_CHECKING:
    from robustera.core.result import RunResult


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def export(result: RunResult, path: Path, **kwargs: Any) -> Path:
    suffix = path.suffix.lower()
    if suffix == ".html":
        return _write(path, render_html(result, **kwargs))
    if suffix == ".json":
        return _write(path, result.to_json())
    if suffix == ".csv":
        return _write(path, records_csv(result))
    if suffix == ".tex":
        return _write(path, latex_tables(result))
    if suffix in (".pdf", ".png"):
        from robustera.reporting.figures import save_figures

        return save_figures(result, path)
    if suffix == ".svg":
        try:
            from robustera.reporting.figures import save_figures

            return save_figures(result, path)
        except ImportError:  # pragma: no cover - matplotlib missing
            from robustera.reporting.svg import stress_curve_svg

            curves = list(result.atlas.curves.values())
            svg = stress_curve_svg(curves[0]) if curves else "<svg/>"
            return _write(path, svg.replace("var(--surface-1)", "#ffffff"))
    if suffix == "":
        return save_bundle(result, path)
    raise ValueError(
        f"unsupported export format {suffix!r} "
        "(use .html .json .csv .tex .svg .pdf .png or a directory)"
    )


BUNDLE_FORMATS = ("html", "json", "csv", "tex", "pdf")


def save_bundle(result: RunResult, directory: Path, formats: Sequence[str] | None = None) -> Path:
    """Write the replay bundle.

    Always written (needed for replay): ``manifest.json``, ``report.json``,
    ``records.jsonl``. Optional, by ``formats`` (default: all): ``html`` → report.html,
    ``csv`` → evaluations.csv, ``tex`` → tables.tex, ``pdf`` → figures.pdf (needs
    Matplotlib: skipped silently by default, with a warning when requested explicitly).
    ``json`` is implied."""
    fmts = set(BUNDLE_FORMATS if formats is None else formats)
    unknown = fmts - set(BUNDLE_FORMATS)
    if unknown:
        raise ValueError(f"unknown report formats {sorted(unknown)}; use {BUNDLE_FORMATS}")
    directory.mkdir(parents=True, exist_ok=True)
    doc = result.to_dict()
    _write(directory / "manifest.json", json.dumps(doc["manifest"], indent=2))
    _write(directory / "report.json", json.dumps(doc, indent=2))
    _write(directory / "records.jsonl", "".join(json.dumps(r) + "\n" for r in doc["records"]))
    if "html" in fmts:
        _write(directory / "report.html", render_html(result))
    if "csv" in fmts:
        _write(directory / "evaluations.csv", records_csv(result))
    if "tex" in fmts:
        _write(directory / "tables.tex", latex_tables(result))
    if "pdf" in fmts:
        try:
            from robustera.reporting.figures import save_figures

            save_figures(result, directory / "figures.pdf")
        except ImportError:
            if formats is None:
                return directory
            warnings.warn(
                "pdf figures need matplotlib (pip install robustera[plot]); skipped",
                RobusteraWarning,
                stacklevel=2,
            )
    return directory


__all__ = [
    "export",
    "json_schema",
    "latex_tables",
    "records_csv",
    "render_html",
    "save_bundle",
    "validate_report",
]
