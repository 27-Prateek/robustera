"""HTML report rendering (Jinja2 with autoescaping; no JavaScript)."""

from __future__ import annotations

from importlib import resources
from typing import TYPE_CHECKING, Any

import numpy as np
from jinja2 import Environment, select_autoescape

from robustera.reporting.svg import atlas_map_svg, convergence_svg, stress_curve_svg

if TYPE_CHECKING:
    from robustera.core.result import RunResult


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "—"
        return f"{float(v):.4g}"
    return str(v)


def _pct(v: Any) -> str:
    return "—" if v is None else f"{100 * float(v):.1f}%"


def _env() -> Environment:
    env = Environment(
        autoescape=select_autoescape(default=True, default_for_string=True),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.globals.update(fmt=_fmt, pct=_pct)
    return env


def render_html(result: RunResult, *, standalone: bool = True, title: str | None = None) -> str:
    d = result.to_dict()
    manifest = d["manifest"]
    dims = manifest["space"]["dimensions"]
    curves = []
    for c in d["atlas"]["curves"].values():
        c = dict(c)
        c["svg"] = stress_curve_svg(c)
        curves.append(c)
    atlas_svg = ""
    atlas_note = ""
    grid = (d["atlas"]["predicted"] or {}).get("grid")
    observed = [
        r
        for r in d["records"]
        if r["split"] == "search"
        and r["u"] is not None
        and r["status"] not in ("invalid", "skipped")
    ]
    if len(dims) >= 2:
        atlas_svg = atlas_map_svg(dims[:2], observed, grid if len(dims) == 2 else None)
        if len(dims) > 2:
            atlas_note = (
                f"Projection of the {len(dims)}-dimensional space onto its first two "
                "dimensions (other dimensions vary across points)."
            )
    elif len(dims) == 1:
        atlas_note = "One-dimensional space: see the stress curve above."
    diag = manifest["searcher"].get("diagnostics") or {}
    conv = convergence_svg(diag.get("trace") or [])
    unit = manifest.get("bootstrap_unit", "row")
    tpl = (
        resources.files("robustera.reporting")
        .joinpath("templates/report.html.j2")
        .read_text(encoding="utf-8")
    )
    return (
        _env()
        .from_string(tpl)
        .render(
            standalone=standalone,
            title=title or f"{manifest['run_spec']['task']} · {manifest['model']['adapter']}",
            manifest=manifest,
            decision=d["decision"],
            reasons=d["reasons"],
            summary=d["summary"],
            gate_dirs=[g.direction for g in result.spec.gates],
            baseline=d["baseline"],
            curves=curves,
            atlas=d["atlas"],
            atlas_svg=atlas_svg,
            atlas_note=atlas_note,
            has_grid=grid is not None and len(dims) == 2,
            shrink=d["shrink"],
            confirmation=d["confirmation"],
            subgroups=d["subgroups"],
            shifts=d["shifts"],
            records=d["records"],
            convergence_svg=conv,
            boot_unit=unit,
        )
    )
