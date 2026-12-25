"""Human-readable terminal output: run summaries, validation and replay results, progress.

Everything here is presentation only. It reads the same ``report.json`` document that a run
writes (or the replay result) and never changes a decision. Machine-readable JSON stays
available with ``--format json``, and is the default when stdout is not a terminal, so
scripts that parse the output keep working.
"""

from __future__ import annotations

import os
import shlex
import sys
import time
from collections.abc import Mapping, Sequence
from typing import Any, TextIO

import typer

DECISION_COLOURS = {"pass": "green", "fail": "red", "inconclusive": "yellow", "invalid": "red"}
EXIT_CODES = {"pass": 0, "fail": 1, "inconclusive": 1, "invalid": 2}
_UNBUDGETED = ("baseline", "subgroup", "natural_shift")


# --------------------------------------------------------------------------- terminal
def use_colour(stream: TextIO) -> bool:
    """Colour only on a terminal, and never when ``NO_COLOR`` is set (no-color.org)."""
    if os.environ.get("NO_COLOR"):
        return False
    return bool(getattr(stream, "isatty", lambda: False)())


def _unicode(stream: TextIO) -> bool:
    enc = (getattr(stream, "encoding", None) or "").lower()
    return "utf" in enc


def resolve_format(fmt: str, stream: TextIO | None = None) -> str:
    """``auto`` gives text on a terminal and JSON otherwise (pipes, files, CI)."""
    if fmt not in ("auto", "text", "json"):
        raise typer.BadParameter("format must be auto, text or json")
    if fmt != "auto":
        return fmt
    stream = stream or sys.stdout
    return "text" if getattr(stream, "isatty", lambda: False)() else "json"


class _Style:
    def __init__(self, colour: bool, unicode: bool) -> None:
        self.colour = colour
        self.rule_char = "─" if unicode else "-"
        self.bullet = "•" if unicode else "*"
        self.ok = "✔" if unicode else "OK"
        self.bad = "✘" if unicode else "X"
        self.ge = "≥" if unicode else ">="
        self.le = "≤" if unicode else "<="
        self.dash = "–" if unicode else "-"

    def __call__(self, text: str, fg: str | None = None, bold: bool = False) -> str:
        if not self.colour:
            return text
        return typer.style(text, fg=fg, bold=bold)

    def rule(self, width: int = 64) -> str:
        return self(self.rule_char * width, fg="bright_black")


def _style_for(stream: TextIO | None, colour: bool | None) -> _Style:
    stream = stream or sys.stdout
    return _Style(use_colour(stream) if colour is None else colour, _unicode(stream))


# --------------------------------------------------------------------------- helpers
def _wrap(text: str, indent: int, width: int) -> list[str]:
    import textwrap

    return textwrap.wrap(
        text, width=max(40, width), subsequent_indent=" " * indent, break_on_hyphens=False
    ) or [text]


def _fmt(v: Any) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, (int, float)):
        return f"{v:.4g}"
    return str(v)


def _direction(metric: str) -> str:
    try:
        from robustera.metrics.registry import get_metric

        return get_metric(metric).direction
    except Exception:  # unknown or custom metric: no direction claim
        return "higher"


def _gate_text(g: Mapping[str, Any], s: _Style) -> str:
    op = s.ge if _direction(str(g["metric"])) == "higher" else s.le
    return f"{g['metric']} {op} {_fmt(g['threshold'])}"


def _dims(doc: Mapping[str, Any]) -> dict[str, str]:
    space = (doc.get("manifest") or {}).get("space") or {}
    return {d["name"]: d.get("kind", "float") for d in space.get("dimensions", [])}


def in_envelope(
    values: Mapping[str, Any], envelope: Mapping[str, Any] | None, kinds: Mapping[str, str]
) -> bool:
    """Same rule as the runner: every constrained dimension inside its bounds or choices."""
    if not envelope:
        return False
    for name, cond in envelope.items():
        if name not in values:
            return False
        v = values[name]
        if kinds.get(name) == "categorical" or isinstance(v, str):
            if v not in cond:
                return False
        elif not (float(cond[0]) - 1e-12 <= float(v) <= float(cond[1]) + 1e-12):
            return False
    return True


def _envelope_text(envelope: Mapping[str, Any] | None, s: _Style) -> str:
    if not envelope:
        return "none declared (failures are reported but do not block release)"
    parts = []
    for k, c in envelope.items():
        if (
            isinstance(c, (list, tuple))
            and len(c) == 2
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in c)
        ):
            parts.append(f"{k} {_fmt(c[0])}{s.dash}{_fmt(c[1])}")
        else:
            parts.append(f"{k} in {list(c)}")
    return ", ".join(parts)


def _failure_line(e: Mapping[str, Any], gates: Sequence[Mapping[str, Any]], s: _Style) -> str:
    metrics = e.get("metrics") or {}
    vals = ", ".join(
        f"{g['metric']} {_fmt(metrics[g['metric']])}" for g in gates if g["metric"] in metrics
    )
    p = e.get("p_adjusted", e.get("p_value"))
    tail = f"  {vals}" if vals else ""
    if e.get("status") == "error":
        tail += "  (model error on the holdout)"
    elif p is not None:
        tail += f"  (adjusted p = {float(p):.3g})"
    return f"   {s.bullet} {e.get('description', e.get('values'))}{tail}"


# --------------------------------------------------------------------------- run summary
def render_run(
    doc: Mapping[str, Any],
    out_dir: str | None = None,
    *,
    stream: TextIO | None = None,
    colour: bool | None = None,
    max_items: int = 5,
    width: int | None = None,
) -> str:
    """Summary of one run, from its ``report.json`` document. Long lines wrap at ``width``
    (default: the terminal's width, at most 100) with a hanging indent."""
    s = _style_for(stream, colour)
    if width is None:
        import shutil

        width = min(100, shutil.get_terminal_size((100, 24)).columns)
    summ = doc.get("summary") or {}
    decision = str(doc.get("decision", summ.get("decision", "invalid")))
    reasons = list(doc.get("reasons") or summ.get("reasons") or [])
    gates = list(summ.get("gates") or [])
    spec = (doc.get("manifest") or {}).get("run_spec") or {}
    envelope = spec.get("envelope")
    kinds = _dims(doc)
    conf = doc.get("confirmation") or None
    colour_name = DECISION_COLOURS.get(decision, "red")

    lines = [s.rule()]
    head = s(f"  RESULT: {decision.upper()}", fg=colour_name, bold=True)
    lines.append(f"{head}   (exit code {EXIT_CODES.get(decision, 2)})")
    lines.append(s.rule())
    if gates:
        lines.append("  Quality bar:    " + ", ".join(_gate_text(g, s) for g in gates))
    base = summ.get("baseline_confirm") or summ.get("baseline_search") or {}
    where = "holdout" if summ.get("baseline_confirm") else "search data"
    if gates and base:
        vals = ", ".join(
            f"{g['metric']} {_fmt(base[g['metric']])}" for g in gates if g["metric"] in base
        )
        lines.append(f"  Clean model:    {vals}  ({where})")
    lines.append("  Must handle:    " + _envelope_text(envelope, s))
    lines.append("")
    if reasons:
        lines.append(s("  Why:", bold=True))
        for r in reasons:
            lines.extend(_wrap(f"   {s.bullet} {r}", indent=5, width=width))
        lines.append("")

    if conf is not None:
        confirmed = [e for e in conf.get("scenarios", []) if e.get("confirmed")]
        inside = [e for e in confirmed if in_envelope(e.get("values", {}), envelope, kinds)]
        outside = [e for e in confirmed if e not in inside]

        def by_p(e: Mapping[str, Any]) -> float:
            p = e.get("p_adjusted", e.get("p_value"))
            return 1.0 if p is None else float(p)  # p = 0 sorts first, not last

        def listed(items: list[Mapping[str, Any]]) -> list[str]:
            out = [_failure_line(e, gates, s) for e in sorted(items, key=by_p)[:max_items]]
            if len(items) > max_items:
                out.append(f"   ... and {len(items) - max_items} more (see the report)")
            return out

        if envelope:
            if inside:
                lines.append(
                    s(f"  Confirmed failures inside the envelope: {len(inside)}", fg="red")
                )
                lines.extend(listed(inside))
            else:
                lines.append("  Confirmed failures inside the envelope: none")
            if outside:
                lines.append(
                    f"  Confirmed failures outside it (reported, not blocking): {len(outside)}"
                )
                lines.extend(listed(outside))
        else:
            lines.append(f"  Confirmed failures on the holdout: {len(confirmed)}")
            lines.extend(listed(confirmed))
        lines.append(
            f"  Holdout tests: {conf.get('family_size', 0)} scenario(s), "
            f"alpha {_fmt(conf.get('alpha'))}, {conf.get('correction', 'holm')} correction"
        )
    else:
        lines.append("  No holdout data: failures were not confirmed on independent data.")

    lsf = (doc.get("atlas") or {}).get("least_severe_failure")
    if lsf:
        lines.append(
            f"  Mildest failure seen in search: {lsf.get('description', lsf.get('values'))}"
        )
    if summ:
        lines.append(
            f"  Evaluations:    {summ.get('evaluations', 0)} search + "
            f"{summ.get('confirm_evaluations', 0)} holdout, {_fmt(summ.get('seconds', 0))} s"
            + (f" (stopped: {summ['stop_reason']})" if summ.get("stop_reason") else "")
        )
    if out_dir is not None:
        lines.append("")
        html = os.path.join(out_dir, "report.html")
        if os.path.exists(html):
            lines.append(f"  Report:   {html}")
            lines.append(f"  Open it:  robustera open {shlex.quote(out_dir)}")
        lines.append(f"  Replay:   robustera replay {shlex.quote(out_dir)}")
    lines.append(s.rule())
    return "\n".join(lines)


# --------------------------------------------------------------------------- validate
def render_validate(
    info: Mapping[str, Any], *, stream: TextIO | None = None, colour: bool | None = None
) -> str:
    s = _style_for(stream, colour)
    lines = [s(f"{s.ok} Config is valid: {info.get('config', '')}", fg="green", bold=True)]
    if info.get("task"):
        lines.append(f"  Task:        {info['task']}")
    if info.get("model"):
        lines.append(f"  Model:       {info['model']}")
    conf_rows = info.get("confirm_rows")
    lines.append(
        f"  Data:        {info.get('search_rows')} search rows, "
        + (f"{conf_rows} holdout rows" if conf_rows is not None else "no holdout (not recommended)")
    )
    if info.get("gates"):
        lines.append("  Quality bar: " + ", ".join(_gate_text(g, s) for g in info["gates"]))
    ranges = info.get("ranges") or {}
    if ranges:
        lines.append("  Scenarios:   " + ", ".join(f"{k} {v}" for k, v in ranges.items()))
    lines.append("  Must handle: " + _envelope_text(info.get("envelope"), s))
    if info.get("budget"):
        b = info["budget"]
        lines.append(
            f"  Budget:      {b.get('max_evaluations')} search + "
            f"{b.get('confirmation_evaluations')} holdout evaluations"
        )
    if info.get("config"):
        flag = " --trust-model" if info.get("trust_model") else ""
        lines.append(f"  Next:        robustera run {shlex.quote(str(info['config']))}{flag}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- replay
def render_replay(
    rep: Mapping[str, Any], *, stream: TextIO | None = None, colour: bool | None = None
) -> str:
    s = _style_for(stream, colour)
    ok = bool(rep.get("ok"))
    n, m = rep.get("n_checked", 0), rep.get("n_matched", 0)
    if ok:
        head = s(f"{s.ok} REPLAY OK", fg="green", bold=True)
        lines = [f"{head}: {m} of {n} evaluations reproduced"]
    else:
        head = s(f"{s.bad} REPLAY MISMATCH", fg="red", bold=True)
        lines = [f"{head}: {m} of {n} evaluations reproduced"]
    if "conclusions_verified" in rep:
        lines.append(
            "  Conclusions (decision, confirmation): "
            + ("verified" if rep["conclusions_verified"] else s("NOT verified", fg="red"))
        )
    fps = rep.get("fingerprints") or {}
    if fps:
        lines.append(
            "  Fingerprints: " + ", ".join(f"{k} {s.ok if v else s.bad}" for k, v in fps.items())
        )
    if rep.get("missing_splits"):
        lines.append(f"  Missing splits: {', '.join(map(str, rep['missing_splits']))}")
    problems = list(rep.get("mismatches") or []) + list(rep.get("conclusion_mismatches") or [])
    for p in problems[:8]:
        lines.append(f"   {s.bullet} {str(p)[:200]}")
    if len(problems) > 8:
        lines.append(f"   ... and {len(problems) - 8} more (use --format json)")
    return "\n".join(lines)


# --------------------------------------------------------------------------- progress
class Progress:
    """One updating status line on a terminal: evaluations done, failures so far, time.

    Search may stop early (convergence); once the holdout phase starts, the search part of
    the bar is shown as complete."""

    def __init__(
        self,
        max_search: int,
        max_confirm: int,
        stream: TextIO | None = None,
        colour: bool | None = None,
        width: int = 24,
    ) -> None:
        self.stream = stream or sys.stderr
        self.s = _style_for(self.stream, colour)
        self.max_search = max(1, int(max_search))
        self.max_confirm = max(0, int(max_confirm))
        self.width = width
        self.search = self.confirm = self.failures = 0
        self.phase = "starting"
        self.t0 = time.perf_counter()
        self._last = 0.0
        self._len = 0
        self._full = "█" if _unicode(self.stream) else "#"
        self._empty = "░" if _unicode(self.stream) else "-"
        self.sep = " · " if _unicode(self.stream) else " | "

    def update(self, r: Any) -> None:
        phase = str(getattr(r, "phase", ""))
        split = getattr(r, "split", "search")
        if phase == "confirm":
            self.confirm += 1
        elif split == "search" and phase not in _UNBUDGETED:
            self.search += 1
            if getattr(r, "failed", None) or getattr(r, "status", None) == "error":
                self.failures += 1  # the same rule as summary["observed_failures"]
        self.phase = phase or self.phase
        now = time.perf_counter()
        if now - self._last >= 0.1 or phase == "confirm":
            self._last = now
            self._draw()

    def _draw(self) -> None:
        total = self.max_search + self.max_confirm
        done_search = self.max_search if self.confirm else min(self.search, self.max_search)
        frac = min(1.0, (done_search + min(self.confirm, self.max_confirm)) / total)
        n = int(round(frac * self.width))
        bar = self._full * n + self._empty * (self.width - n)
        el = int(time.perf_counter() - self.t0)
        parts = [f"search {min(self.search, self.max_search)}/{self.max_search}"]
        if self.max_confirm:
            parts.append(f"holdout {self.confirm}/{self.max_confirm}")
        parts.append(f"failures seen {self.failures}")
        parts.append(f"{el // 60}:{el % 60:02d}")
        text = f"  {self.s(bar, fg='cyan')} {frac * 100:3.0f}%  " + self.sep.join(parts)
        text += f"  [{self.phase}]"
        pad = max(0, self._len - len(text))
        self.stream.write("\r" + text + " " * pad)
        self.stream.flush()
        self._len = len(text)

    def close(self) -> None:
        if self._len:
            self.stream.write("\r" + " " * self._len + "\r")
            self.stream.flush()
            self._len = 0
