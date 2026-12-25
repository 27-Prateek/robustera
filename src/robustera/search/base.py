"""Search strategy contract and the non-adaptive baselines (grid, random, Sobol).

Searchers work in the unit hypercube of a :class:`~robustera.scenarios.ScenarioSpace` and
never touch models or data: they *propose* points and *observe* margins through a
:class:`History`. This keeps search independent of the model framework.
"""

from __future__ import annotations

import itertools
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.stats import qmc

from robustera.core.registry import Registry
from robustera.core.rng import derive_seed
from robustera.scenarios.spec import ScenarioSpace


@dataclass
class History:
    """Observed evaluations in unit-cube coordinates."""

    ndim: int
    U: list[np.ndarray] = field(default_factory=list)
    g: list[float | None] = field(default_factory=list)
    se: list[float | None] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)  # cost signal (estimate or time)
    status: list[str] = field(default_factory=list)

    def add(
        self, u: np.ndarray, g: float | None, se: float | None, seconds: float, status: str
    ) -> None:
        self.U.append(np.asarray(u, dtype=float))
        self.g.append(g)
        self.se.append(se)
        self.seconds.append(float(seconds))
        self.status.append(status)

    def __len__(self) -> int:
        return len(self.U)

    def observed(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points with a usable margin (errors with a known worst margin included)."""
        idx = [i for i, v in enumerate(self.g) if v is not None and np.isfinite(v)]
        if not idx:
            return np.empty((0, self.ndim)), np.empty(0), np.empty(0)
        U = np.stack([self.U[i] for i in idx])
        g = np.array([self.g[i] for i in idx], dtype=float)
        se = np.array([self.se[i] if self.se[i] is not None else 0.0 for i in idx], dtype=float)
        return U, g, se

    def all_points(self) -> np.ndarray:
        return np.stack(self.U) if self.U else np.empty((0, self.ndim))


def sobol_points(n: int, d: int, seed: int, skip: int = 0) -> np.ndarray:
    """First ``n`` points (after ``skip``) of a scrambled Sobol sequence."""
    eng = qmc.Sobol(d=d, scramble=True, seed=seed % (2**32 - 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # balance warning for non powers of two
        if skip:
            eng.fast_forward(skip)
        return eng.random(n)


class SobolStream:
    """Consecutive points of one scrambled Sobol sequence.

    Points are handed out strictly in sequence order (a buffer holds drawn-but-unused
    points). Never skip blocks of a Sobol sequence: e.g. taking every 16th point collapses
    the first coordinate into [0, 1/16) because of the van der Corput bit reversal.
    """

    def __init__(self, d: int, seed: int, chunk: int = 64) -> None:
        self._eng = qmc.Sobol(d=d, scramble=True, seed=seed % (2**32 - 1))
        self._buf: list[np.ndarray] = []
        self._chunk = chunk

    def pop(self) -> np.ndarray:
        if not self._buf:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._buf = list(self._eng.random(self._chunk))[::-1]
        return self._buf.pop()

    def take(
        self,
        n: int,
        accept: Any,
        max_draws: int = 100_000,
    ) -> list[np.ndarray]:
        """Next ``n`` points (in order) for which ``accept(u)`` returns a point or None."""
        out: list[np.ndarray] = []
        draws = 0
        while len(out) < n and draws < max_draws:
            draws += 1
            v = accept(self.pop())
            if v is not None:
                out.append(v)
        return out


def candidate_pool(space: ScenarioSpace, n: int, seed: int) -> np.ndarray:
    """Valid, snapped candidate points (deduplicated)."""
    raw = sobol_points(n, space.ndim, seed)
    pts = space.snap_many(raw)
    mask = space.valid_mask(pts)
    pts = pts[mask]
    if len(pts) == 0:
        return pts
    _, keep = np.unique(np.round(pts, 9), axis=0, return_index=True)
    return pts[np.sort(keep)]


class Searcher(ABC):
    """Proposes points of the unit cube; adaptive searchers use the history."""

    name: str = "base"
    adaptive: bool = False

    def __init__(self, space: ScenarioSpace, seed: int = 0, **options: Any) -> None:
        self.space = space
        self.seed = seed
        self.options = options
        self.stop_reason: str | None = None

    @abstractmethod
    def propose(self, history: History, n: int, total: int) -> np.ndarray:
        """Return up to ``n`` new points (``total`` = full search budget for planning).

        An empty array means the searcher has nothing more to propose.
        """

    def diagnostics(self) -> dict[str, Any]:
        return {}

    def _valid(self, pts: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return pts
        pts = self.space.snap_many(pts)
        return pts[self.space.valid_mask(pts)]


SEARCHERS: Registry[type[Searcher]] = Registry("searcher")


def register_searcher(cls: type[Searcher]) -> type[Searcher]:
    SEARCHERS.add(cls.name, cls)
    return cls


@register_searcher
class RandomSearch(Searcher):
    """Uniform random points (constraint-rejection)."""

    name = "random"

    def __init__(self, space: ScenarioSpace, seed: int = 0, **options: Any) -> None:
        super().__init__(space, seed, **options)
        self._rng = np.random.default_rng(derive_seed(seed, "random-search"))

    def propose(self, history: History, n: int, total: int) -> np.ndarray:
        out: list[np.ndarray] = []
        tries = 0
        while len(out) < n and tries < 100:
            pts = self._valid(self._rng.random((max(n * 4, 16), self.space.ndim)))
            out.extend(pts[: n - len(out)])
            tries += 1
        if not out:
            self.stop_reason = "no_valid_points"
        return np.array(out).reshape(-1, self.space.ndim)


@register_searcher
class SobolSearch(Searcher):
    """Scrambled Sobol low-discrepancy sequence, consumed in order (invalid points and
    duplicates after snapping are skipped)."""

    name = "sobol"

    def __init__(self, space: ScenarioSpace, seed: int = 0, **options: Any) -> None:
        super().__init__(space, seed, **options)
        self._stream = SobolStream(space.ndim, derive_seed(seed, "sobol-search"))

    def propose(self, history: History, n: int, total: int) -> np.ndarray:
        seen = {tuple(np.round(u, 9).tolist()) for u in history.U}
        out = self._stream.take(n, lambda u: _accept(self.space, u, seen), max_draws=1000 * n)
        if not out:
            self.stop_reason = "no_valid_points"
        return np.array(out).reshape(-1, self.space.ndim)


def _accept(space: ScenarioSpace, u: np.ndarray, seen: set[tuple[float, ...]]) -> np.ndarray | None:
    """Snap ``u``; return it if valid and unseen (and mark it seen), else None."""
    v = space.snap(u)
    key = tuple(np.round(v, 9).tolist())
    if key in seen or not space.is_valid(space.decode(v)):
        return None
    seen.add(key)
    return v


@register_searcher
class GridSearch(Searcher):
    """Full factorial grid with as many levels per dimension as the budget allows.

    Levels are increased one dimension at a time while the grid still fits the budget, so
    the grid uses at most ``total`` evaluations. Categorical dimensions use all choices.
    Invalid grid points (constraints) are dropped.
    """

    name = "grid"

    def __init__(self, space: ScenarioSpace, seed: int = 0, **options: Any) -> None:
        super().__init__(space, seed, **options)
        self._points: np.ndarray | None = None
        self._pos = 0

    def _build(self, total: int) -> np.ndarray:
        dims = self.space.dimensions
        levels = []
        for d in dims:
            if d.kind == "categorical":
                assert d.choices is not None
                levels.append(len(d.choices))
            else:
                levels.append(2)
        fixed = [d.kind == "categorical" for d in dims]
        if not all(fixed):
            changed = True
            while changed:
                changed = False
                for i, _ in enumerate(dims):
                    if fixed[i]:
                        continue
                    lo_i, hi_i = dims[i].low, dims[i].high
                    if (
                        dims[i].kind == "int"
                        and lo_i is not None
                        and hi_i is not None
                        and levels[i] >= int(hi_i - lo_i) + 1
                    ):
                        continue
                    trial = list(levels)
                    trial[i] += 1
                    if int(np.prod(trial)) <= total:
                        levels = trial
                        changed = True
        axes = []
        for d, k in zip(dims, levels):
            if d.kind == "categorical":
                axes.append([(i + 0.5) / k for i in range(k)])
            else:
                axes.append(list(np.linspace(0.0, 1.0, k)))
        pts = np.array(list(itertools.product(*axes)), dtype=float)
        pts = self._valid(pts)
        _, keep = np.unique(np.round(pts, 9), axis=0, return_index=True)
        self.levels = levels
        return pts[np.sort(keep)][:total]

    def propose(self, history: History, n: int, total: int) -> np.ndarray:
        if self._points is None:
            self._points = self._build(total)
        out = self._points[self._pos : self._pos + n]
        self._pos += len(out)
        if len(out) == 0:
            self.stop_reason = "grid_exhausted"
        return out

    def diagnostics(self) -> dict[str, Any]:
        return {"levels": getattr(self, "levels", None)}
