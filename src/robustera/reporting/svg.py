"""Dependency-free SVG figures for HTML reports.

Colours are CSS custom properties defined by the report stylesheet (light and dark
variants), so charts follow the page theme. Every mark carries an SVG ``<title>`` that
browsers show as a hover tooltip, and failure state is encoded by marker *shape* as well as
colour (never colour alone). All text is XML-escaped.
"""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from typing import Any

import numpy as np

W, H = 560, 320
PAD_L, PAD_R, PAD_T, PAD_B = 64, 24, 20, 48


def _fmt(v: float) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:.3g}"


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / max(1, n)
    mag = 10 ** np.floor(np.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    start = np.ceil(lo / step) * step
    return [float(x) for x in np.arange(start, hi + step * 1e-9, step)]


class _Scale:
    def __init__(self, lo: float, hi: float, a: float, b: float) -> None:
        if hi - lo < 1e-12:
            lo, hi = lo - 0.5, hi + 0.5
        self.lo, self.hi, self.a, self.b = lo, hi, a, b

    def __call__(self, v: float) -> float:
        return self.a + (v - self.lo) / (self.hi - self.lo) * (self.b - self.a)


def _frame(
    title: str,
    xlabel: str,
    ylabel: str,
    sx: _Scale,
    sy: _Scale,
    xticks: Sequence[float],
    yticks: Sequence[float],
    xticklabels: Sequence[str] | None = None,
) -> list[str]:
    out = [
        f'<svg class="rb-chart" viewBox="0 0 {W} {H}" role="img" '
        f'aria-label="{escape(title)}" xmlns="http://www.w3.org/2000/svg">',
        f"<title>{escape(title)}</title>",
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="var(--surface-1)"/>',
    ]
    for t in yticks:
        y = sy(t)
        out.append(
            f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{y:.1f}" y2="{y:.1f}" '
            'stroke="var(--grid)" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{PAD_L - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'class="rb-tick">{escape(_fmt(t))}</text>'
        )
    labels = xticklabels or [_fmt(t) for t in xticks]
    for t, lab in zip(xticks, labels):
        x = sx(t)
        out.append(
            f'<text x="{x:.1f}" y="{H - PAD_B + 18}" text-anchor="middle" '
            f'class="rb-tick">{escape(str(lab))}</text>'
        )
    out.append(
        f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{H - PAD_B}" y2="{H - PAD_B}" '
        'stroke="var(--axis)" stroke-width="1"/>'
    )
    out.append(
        f'<text x="{(PAD_L + W - PAD_R) / 2:.1f}" y="{H - 8}" text-anchor="middle" '
        f'class="rb-axis-title">{escape(xlabel)}</text>'
    )
    out.append(
        f'<text transform="translate(14 {(PAD_T + H - PAD_B) / 2:.1f}) rotate(-90)" '
        f'text-anchor="middle" class="rb-axis-title">{escape(ylabel)}</text>'
    )
    return out


def _cross(x: float, y: float, r: float = 5.0) -> str:
    return (
        f'<path d="M{x - r:.1f},{y - r:.1f}L{x + r:.1f},{y + r:.1f}M{x - r:.1f},'
        f'{y + r:.1f}L{x + r:.1f},{y - r:.1f}" stroke="var(--critical)" '
        'stroke-width="2.5" stroke-linecap="round"/>'
    )


def stress_curve_svg(curve: dict[str, Any]) -> str:
    """Metric versus one severity dimension with threshold and failure markers."""
    pts = [p for p in curve["points"] if p[1] is not None]
    name, metric = curve["dimension"], curve["metric"]
    thr = curve.get("threshold")
    numeric = all(isinstance(p[0], (int, float)) and not isinstance(p[0], bool) for p in pts)
    if not pts:
        return f'<p class="rb-muted">No observed points for {escape(name)}.</p>'
    if numeric:
        xs = [float(p[0]) for p in pts]
        xlabels = None
    else:
        cats = list(dict.fromkeys(str(p[0]) for p in pts))
        xs = [float(cats.index(str(p[0]))) for p in pts]
        xlabels = cats
    ys = [float(p[1]) for p in pts]
    lo_y = min([*ys, thr if thr is not None else ys[0]])
    hi_y = max([*ys, thr if thr is not None else ys[0]])
    padd = 0.08 * (hi_y - lo_y or 1.0)
    sx = _Scale(min(xs), max(xs), PAD_L + 10, W - PAD_R - 10)
    sy = _Scale(lo_y - padd, hi_y + padd, H - PAD_B, PAD_T)
    xt = sorted(set(xs)) if not numeric else _ticks(min(xs), max(xs))
    xt = [t for t in xt if min(xs) - 1e-9 <= t <= max(xs) + 1e-9]
    out = _frame(
        f"{metric} vs {name}", name, metric, sx, sy, xt, _ticks(lo_y - padd, hi_y + padd), xlabels
    )
    order = np.argsort(xs, kind="stable")
    path = "M" + "L".join(f"{sx(xs[i]):.1f},{sy(ys[i]):.1f}" for i in order)
    if thr is not None:
        y = sy(thr)
        out.append(
            f'<line x1="{PAD_L}" x2="{W - PAD_R}" y1="{y:.1f}" y2="{y:.1f}" '
            'stroke="var(--text-secondary)" stroke-width="1.5" stroke-dasharray="5 4"/>'
        )
        out.append(
            f'<text x="{W - PAD_R}" y="{y - 6:.1f}" text-anchor="end" '
            f'class="rb-label">threshold {escape(_fmt(thr))}</text>'
        )
    out.append(
        f'<path d="{path}" fill="none" stroke="var(--series-1)" stroke-width="2" '
        'stroke-linejoin="round"/>'
    )
    for i in order:
        p = pts[i]
        x, y = sx(xs[i]), sy(ys[i])
        tip = escape(f"{name} = {p[0]!s}\n{metric} = {_fmt(ys[i])}\nstatus: {p[4]}")
        if p[4] in ("fail", "error") or (thr is not None and _is_fail(curve, ys[i])):
            out.append(
                f'<g><title>{tip}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="9" '
                f'fill="transparent"/>{_cross(x, y)}</g>'
            )
        else:
            out.append(
                f'<g><title>{tip}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="9" '
                f'fill="transparent"/><circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" '
                'fill="var(--series-1)" stroke="var(--surface-1)" stroke-width="2"/></g>'
            )
    out.append("</svg>")
    return "".join(out)


def _is_fail(curve: dict[str, Any], y: float) -> bool:
    thr = curve["threshold"]
    return bool(y < thr) if curve.get("direction", "higher") == "higher" else bool(y > thr)


def _diverging(v: float, vmax: float) -> str:
    """Blue (pass) <-> gray <-> red (fail) for margin values."""
    t = float(np.clip(v / (vmax or 1.0), -1.0, 1.0))
    mid = np.array([0xEF, 0xEF, 0xEF], dtype=float)
    pos = np.array([0x25, 0x7D, 0xE0], dtype=float)
    neg = np.array([0xEC, 0x46, 0x47], dtype=float)
    c = mid + (pos - mid) * t if t >= 0 else mid + (neg - mid) * (-t)
    return "#" + "".join(f"{int(round(x)):02x}" for x in c)


def atlas_map_svg(
    dims: Sequence[dict[str, Any]],
    observed: Sequence[dict[str, Any]],
    grid: dict[str, Any] | None,
) -> str:
    """2-D failure atlas: surrogate-predicted margin heatmap (if available) with observed
    points (circle = pass, cross = fail, ring = uncertain) in unit coordinates."""
    d0, d1 = dims[0], dims[1]
    sx = _Scale(0.0, 1.0, PAD_L, W - PAD_R)
    sy = _Scale(0.0, 1.0, H - PAD_B, PAD_T)

    def lab(d: dict[str, Any], u: float) -> str:
        if d.get("kind") == "categorical":
            ch = d["choices"]
            return str(ch[min(int(u * len(ch)), len(ch) - 1)])
        lo, hi = d["low"], d["high"]
        return _fmt(lo + u * (hi - lo))

    ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    out = _frame(
        "Failure atlas", d0["name"], d1["name"], sx, sy, ticks, [], [lab(d0, t) for t in ticks]
    )
    for t in ticks:
        out.append(
            f'<text x="{PAD_L - 8}" y="{sy(t) + 4:.1f}" text-anchor="end" '
            f'class="rb-tick">{escape(lab(d1, t))}</text>'
        )
    if grid is not None:
        U = np.asarray(grid["u"], dtype=float)
        mu = np.asarray(grid["mu"], dtype=float)
        k = int(round(np.sqrt(len(U)))) or 1
        cw = (W - PAD_L - PAD_R) / k
        ch = (H - PAD_T - PAD_B) / k
        vmax = float(np.quantile(np.abs(mu), 0.95)) if len(mu) else 1.0
        for (u0, u1), m in zip(U, mu):
            x = sx(u0) - cw / 2
            y = sy(u1) - ch / 2
            out.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{cw + 0.6:.1f}" '
                f'height="{ch + 0.6:.1f}" fill="{_diverging(m, vmax)}" opacity="0.85"/>'
            )
        # predicted boundary: cells where the sign changes to the right/top neighbour
        mug = mu.reshape(k, k) if len(mu) == k * k else None
        if mug is not None:
            for i in range(k):
                for j in range(k):
                    if i + 1 < k and np.sign(mug[i, j]) != np.sign(mug[i + 1, j]):
                        x = sx((U[(i * k + j)][0] + U[((i + 1) * k + j)][0]) / 2)
                        y = sy(U[i * k + j][1])
                        out.append(
                            f'<rect x="{x - 1:.1f}" y="{y - ch / 2:.1f}" width="2" '
                            f'height="{ch:.1f}" fill="var(--text-primary)"/>'
                        )
                    if j + 1 < k and np.sign(mug[i, j]) != np.sign(mug[i, j + 1]):
                        x = sx(U[i * k + j][0])
                        y = sy((U[i * k + j][1] + U[i * k + j + 1][1]) / 2)
                        out.append(
                            f'<rect x="{x - cw / 2:.1f}" y="{y - 1:.1f}" '
                            f'width="{cw:.1f}" height="2" fill="var(--text-primary)"/>'
                        )
    for p in observed:
        u = p["u"]
        x, y = sx(u[0]), sy(u[1])
        tip = escape(
            f"{p['description']}\nmargin = {_fmt(p['margin'])}\nstatus: {p['status']}"
            f"\nphase: {p['phase']}"
        )
        if p["status"] in ("fail", "error") or (
            p["margin"] is not None and p["margin"] < 0 and p["status"] != "uncertain"
        ):
            mark = (
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="var(--surface-1)" '
                f'opacity="0.9"/>{_cross(x, y)}'
            )
        elif p["status"] == "uncertain":
            mark = (
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="none" '
                'stroke="var(--text-primary)" stroke-width="2"/>'
            )
        else:
            mark = (
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="var(--text-primary)" '
                'stroke="var(--surface-1)" stroke-width="2"/>'
            )
        out.append(
            f'<g><title>{tip}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="9" '
            f'fill="transparent"/>{mark}</g>'
        )
    out.append("</svg>")
    return "".join(out)


def convergence_svg(trace: Sequence[dict[str, Any]]) -> str:
    """Max boundary-misclassification probability per AFBD round."""
    if not trace:
        return ""
    xs = [float(t["n"]) for t in trace]
    ys = [float(t["max_U"]) for t in trace]
    sx = _Scale(min(xs), max(xs), PAD_L + 10, W - PAD_R - 10)
    sy = _Scale(0.0, 0.5, H - PAD_B, PAD_T)
    out = _frame(
        "AFBD convergence",
        "evaluations",
        "max P(sign misclassified)",
        sx,
        sy,
        _ticks(min(xs), max(xs)),
        [0, 0.1, 0.2, 0.3, 0.4, 0.5],
    )
    path = "M" + "L".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
    out.append(f'<path d="{path}" fill="none" stroke="var(--series-1)" stroke-width="2"/>')
    for x, y in zip(xs, ys):
        out.append(
            f"<g><title>{escape(f'n={x:.0f}: max U={y:.3g}')}</title>"
            f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="8" fill="transparent"/></g>'
        )
    out.append("</svg>")
    return "".join(out)
