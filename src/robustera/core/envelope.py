"""Operating-envelope geometry: the envelope box, its corners and an interior design.

A ``pass`` inside a declared envelope must not depend on whether the searcher happened to
sample the envelope. The search explores the whole scenario space and concentrates on its
failure boundary, which may lie entirely outside a narrower envelope. So
the runner always evaluates the envelope's corners (most severe first) and, when the
envelope is smaller than the space, a small space-filling design inside it. The most
severe corners are always locked for holdout confirmation.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.stats import qmc

from robustera.scenarios.spec import Dimension, ScenarioSpace

MAX_CORNERS = 8  # corners evaluated (most severe first)
MAX_LOCKED_CORNERS = 2  # most severe corners always locked for confirmation
INTERIOR_FRACTION = 0.15  # share of the search budget for the interior design


def _bounds(d: Dimension, envelope: Mapping[str, Any]) -> list[Any]:
    """The values a corner may take on dimension ``d``: interval ends or choices."""
    cond = envelope.get(d.name)
    if d.kind == "categorical":
        assert d.choices is not None
        return [c for c in d.choices if cond is None or c in cond]
    assert d.low is not None and d.high is not None
    lo, hi = (d.low, d.high) if cond is None else (float(cond[0]), float(cond[1]))
    lo, hi = max(lo, d.low), min(hi, d.high)
    if d.kind == "int":
        lo, hi = math.ceil(lo - 1e-9), math.floor(hi + 1e-9)
    return [lo] if hi <= lo else [lo, hi]


def covers_space(space: ScenarioSpace, envelope: Mapping[str, Any]) -> bool:
    """True if the envelope imposes no restriction on the scenario space."""
    for d in space.dimensions:
        b = _bounds(d, envelope)
        if d.kind == "categorical":
            assert d.choices is not None
            if len(b) != len(d.choices):
                return False
        elif b[0] > d.low + 1e-12 or b[-1] < d.high - 1e-12:  # type: ignore[operator]
            return False
    return True


def corners(space: ScenarioSpace, envelope: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Valid corners of the envelope box, most severe first (at most ``MAX_CORNERS``).

    Severity ties keep a deterministic order. Constraints may forbid a corner, in which case
    it is skipped (the interior design still samples near it)."""
    axes = [_bounds(d, envelope) for d in space.dimensions]
    out: list[tuple[float, int, dict[str, Any]]] = []
    for i, combo in enumerate(itertools.product(*axes)):
        values = {
            d.name: (int(v) if d.kind == "int" else v) for d, v in zip(space.dimensions, combo)
        }
        if space.is_valid(values):
            out.append((-space.severity(values), i, values))
        if i > 4096:  # high-dimensional spaces: product is truncated, severity order kept
            break
    out.sort(key=lambda t: (t[0], t[1]))
    return [v for _, _, v in out[:MAX_CORNERS]]


def interior(
    space: ScenarioSpace, envelope: Mapping[str, Any], n: int, seed: int
) -> list[dict[str, Any]]:
    """``n`` valid scrambled-Sobol points inside the envelope box (in unit-cube terms)."""
    if n <= 0:
        return []
    lo_u, hi_u = [], []
    for d in space.dimensions:
        b = _bounds(d, envelope)
        if d.kind == "categorical":
            us = sorted(d.encode(c) for c in b)
            assert d.choices is not None
            half = 0.5 / len(d.choices)
            lo_u.append(us[0] - half + 1e-9)
            hi_u.append(us[-1] + half - 1e-9)
        else:
            lo_u.append(d.encode(b[0]))
            hi_u.append(d.encode(b[-1]))
    lo, hi = np.asarray(lo_u), np.asarray(hi_u)
    eng = qmc.Sobol(d=space.ndim, scramble=True, seed=seed % (2**32 - 1))
    out: list[dict[str, Any]] = []
    m = int(2 ** math.ceil(math.log2(max(2, 4 * n))))
    for u in lo + eng.random(m) * (hi - lo):
        values = space.decode(u)
        if all(
            (d.name not in envelope)
            or (values[d.name] in envelope[d.name] if d.kind == "categorical" else True)
            for d in space.dimensions
        ) and space.is_valid(values):
            out.append(values)
        if len(out) >= n:
            break
    return out


def interior_size(space: ScenarioSpace, envelope: Mapping[str, Any], search_cap: int) -> int:
    if covers_space(space, envelope):
        return 0  # the search itself samples the whole envelope
    return max(2 * space.ndim, math.ceil(INTERIOR_FRACTION * search_cap))
