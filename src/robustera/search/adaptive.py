"""Adaptive boundary search: the LSE/straddle baseline and AFBD.

Notation: ``g(u)`` is the margin at unit-cube point ``u`` (failure iff ``g < 0``); a surrogate
gives ``mu(u)`` and ``sigma(u)``.

* **LSE** (baseline) — the straddle heuristic of Bryan et al. (2005) as used for level-set
  estimation by Gotovos et al. (2013): pick ``argmax 1.96 sigma - |mu|``. One point per
  iteration, no cost model, no diversity term, no exploration quota.
* **AFBD** (Adaptive Failure Boundary Discovery) — per candidate:

  - boundary uncertainty ``U = Phi(-|mu|/sigma)`` (probability of misclassifying the sign;
    the AK-MCS "U-function" in probability form, Echard et al. 2011);
  - expected *new* failure discovery ``F = Phi(-mu/sigma) * N(u)`` where the novelty
    ``N(u) = 1 - exp(-(d_fail/ell)^2)`` discounts points near already observed failures;
  - acquisition ``a = (2U + w_F F) / c(u)^gamma`` with ``c`` a learned relative cost
    (log-linear model of the recorded per-evaluation cost, median-normalised; by default
    that cost is the deterministic operator estimate, measured seconds are opt-in) and
    ``gamma < 1``;
  - greedy batch selection with multiplicative local penalisation for diversity;
  - a deterministic exploration quota of space-filling (Sobol) picks;
  - stopping by an epsilon-accuracy rule (after Gotovos et al., 2013): a pool point is
    *classified* fail if ``mu + beta sigma < eps`` and pass if ``mu - beta sigma > -eps``
    (latent sigma, noise excluded); the search declares convergence when the unclassified
    fraction of the pool stays below ``tol`` for ``patience`` rounds, or stops at budget.
    ``eps`` defaults to the median bootstrap SE of the observed margins (the resolution the
    evaluations themselves support). Defaults (tol 0.01, patience 5) were chosen on pilot
    seeds 0-3 of the synthetic benchmark (stop within 0.02 F1 of the 150-evaluation F1);
    reported benchmarks use disjoint seeds.

All quantities are heuristics for allocating evaluations; nothing here is a guarantee.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from scipy.stats import norm

from robustera.core.rng import derive_seed
from robustera.scenarios.spec import ScenarioSpace
from robustera.search.base import (
    History,
    Searcher,
    SobolStream,
    _accept,
    candidate_pool,
    register_searcher,
)
from robustera.search.surrogates import GPSurrogate, Surrogate, make_surrogate


def _min_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    if len(B) == 0:
        return np.full(len(A), np.inf)
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    return np.sqrt(d2.min(axis=1))


class _SurrogateSearcher(Searcher):
    adaptive = True

    def __init__(
        self,
        space: ScenarioSpace,
        seed: int = 0,
        *,
        initial: int | None = None,
        initial_fraction: float = 0.25,
        surrogate: Literal["auto", "gp", "forest"] = "auto",
        pool_size: int = 1024,
        refit_every: int = 5,
        **options: Any,
    ) -> None:
        super().__init__(space, seed, **options)
        self.refit_every = max(1, int(refit_every))
        self._kernel: Any = None
        self._kernel_round = 0
        self.initial = initial
        self.initial_fraction = initial_fraction
        self.surrogate_kind = surrogate
        self.pool_size = pool_size
        self._round = 0
        self._init_stream: SobolStream | None = None
        # own Sobol initial-design points proposed so far. Points evaluated by other phases
        # (clean baseline, axis sweeps) do NOT count: the initial design is always run in
        # full.
        self._n_init = 0
        self.model: Surrogate | None = None
        self.trace: list[dict[str, Any]] = []

    def n_initial(self, total: int) -> int:
        if self.initial is not None:
            return max(2, min(self.initial, total))
        return max(
            min(total, self.space.ndim + 1), min(total, int(np.ceil(self.initial_fraction * total)))
        )

    def diagnostics(self) -> dict[str, Any]:
        return {"n_initial_design": self._n_init, "rounds": self._round}

    def _initial_points(self, history: History, n: int) -> np.ndarray:
        if self._init_stream is None:
            self._init_stream = SobolStream(
                self.space.ndim, derive_seed(self.seed, "initial-design")
            )
        seen = {tuple(np.round(u, 9).tolist()) for u in history.U}
        out = self._init_stream.take(
            n, lambda u: _accept(self.space, u, seen), max_draws=1000 * max(n, 1)
        )
        self._n_init += len(out)
        return np.array(out).reshape(-1, self.space.ndim)

    def fit(self, history: History) -> Surrogate | None:
        """Fit the surrogate. GP hyperparameters are re-optimised every
        ``refit_every`` rounds (and always while data are scarce); in between, the last
        optimised kernel is reused as-is (exact GP conditioning, fixed hyperparameters)."""
        U, g, se = history.observed()
        if len(g) < 2:
            return None
        optimize = (
            self._kernel is None
            or len(g) < 12
            or self._round - self._kernel_round >= self.refit_every
        )
        model = make_surrogate(
            self.surrogate_kind,
            self.space.is_continuous,
            self.space.ndim,
            derive_seed(self.seed, "surrogate", self._round),
            kernel=None if optimize else self._kernel,
            optimize=optimize,
        )
        self.model = model.fit(U, g, se)
        if optimize and isinstance(model, GPSurrogate):
            self._kernel = model.kernel_
            self._kernel_round = self._round
        return self.model

    def pool(self, history: History) -> np.ndarray:
        P = candidate_pool(self.space, self.pool_size, derive_seed(self.seed, "pool", self._round))
        if len(P) and len(history):
            P = P[_min_dist(P, history.all_points()) > 1e-9]
        return P


@register_searcher
class LSESearch(_SurrogateSearcher):
    """Straddle level-set estimation baseline (Bryan et al. 2005; Gotovos et al. 2013)."""

    name = "lse"

    def __init__(
        self, space: ScenarioSpace, seed: int = 0, beta: float = 1.96, **options: Any
    ) -> None:
        super().__init__(space, seed, **options)
        self.beta = beta

    def propose(self, history: History, n: int, total: int) -> np.ndarray:
        n0 = self.n_initial(total)
        if self._n_init < n0:
            pts = self._initial_points(history, min(n, n0 - self._n_init))
            if len(pts):
                return pts
            self._n_init = n0  # no valid unseen space-filling points left
        self._round += 1
        model = self.fit(history)
        P = self.pool(history)
        if model is None or len(P) == 0:
            self.stop_reason = "no_candidates" if len(P) == 0 else None
            return self._initial_points(history, n) if len(P) else np.empty((0, self.space.ndim))
        mu, sd = model.predict(P)
        score = self.beta * sd - np.abs(mu)
        return P[[int(np.argmax(score))]]


@register_searcher
class AFBDSearch(_SurrogateSearcher):
    """Adaptive Failure Boundary Discovery (see module docstring)."""

    name = "afbd"

    def __init__(
        self,
        space: ScenarioSpace,
        seed: int = 0,
        *,
        batch_size: int = 1,
        exploration_fraction: float = 0.1,
        failure_weight: float = 0.5,
        cost_exponent: float = 0.5,
        novelty_scale: float = 0.1,
        diversity_scale: float = 0.05,
        tol: float = 0.01,
        epsilon: float | None = None,
        beta: float = 1.96,
        patience: int = 5,
        min_rounds: int = 5,
        min_evaluations: int | None = None,
        use_cost: bool = True,
        **options: Any,
    ) -> None:
        super().__init__(space, seed, **options)
        if not 0 <= exploration_fraction < 1:
            raise ValueError("exploration_fraction must be in [0, 1)")
        self.batch_size = int(batch_size)
        self.exploration_fraction = exploration_fraction
        self.failure_weight = failure_weight
        self.cost_exponent = cost_exponent
        self.novelty_scale = novelty_scale
        self.diversity_scale = diversity_scale
        self.tol = tol
        # never declare convergence on too little data: early GP fits are overconfident
        self.min_evaluations = 10 * space.ndim if min_evaluations is None else int(min_evaluations)
        self.epsilon = epsilon
        self.beta = beta
        self.patience = patience
        self.min_rounds = min_rounds
        self.use_cost = use_cost
        self._quiet = 0
        self._picks = 0
        self.converged = False

    # ---------------------------------------------------------------- cost model
    def cost(self, history: History, P: np.ndarray) -> np.ndarray:
        """Relative cost (median 1) from a ridge fit of log-seconds on coordinates."""
        if not self.use_cost or len(history) < self.space.ndim + 3:
            return np.ones(len(P))
        X = history.all_points()
        t = np.log(np.maximum(np.asarray(history.seconds), 1e-6))
        if np.std(t) < 0.05:  # costs effectively constant: avoid fitting noise
            return np.ones(len(P))
        A = np.column_stack([np.ones(len(X)), X])
        lam = 1e-2 * np.eye(A.shape[1])
        lam[0, 0] = 0.0
        coef = np.linalg.solve(A.T @ A + lam, A.T @ t)
        c = np.exp(np.column_stack([np.ones(len(P)), P]) @ coef)
        return c / np.median(c)

    # ---------------------------------------------------------------- acquisition
    def scores(self, history: History, P: np.ndarray) -> dict[str, np.ndarray]:
        assert self.model is not None
        mu, sd = self.model.predict(P)
        U = norm.cdf(-np.abs(mu) / sd)
        pf = norm.cdf(-mu / sd)
        Uo, g, _ = history.observed()
        fails = Uo[g < 0] if len(g) else np.empty((0, self.space.ndim))
        scale = self.novelty_scale * np.sqrt(self.space.ndim)
        dfail = _min_dist(P, fails)
        novelty = 1.0 - np.exp(-((dfail / scale) ** 2))
        c = self.cost(history, P)
        acq = (2.0 * U + self.failure_weight * pf * novelty) / c**self.cost_exponent
        return {"mu": mu, "sd": sd, "U": U, "pf": pf, "novelty": novelty, "cost": c, "acq": acq}

    def propose(self, history: History, n: int, total: int) -> np.ndarray:
        n0 = self.n_initial(total)
        if self._n_init < n0:
            pts = self._initial_points(history, min(n, n0 - self._n_init))
            if len(pts):
                return pts
            self._n_init = n0  # no valid unseen space-filling points left
        if self.converged:
            return np.empty((0, self.space.ndim))
        self._round += 1
        model = self.fit(history)
        P = self.pool(history)
        if len(P) == 0:
            self.stop_reason = "no_candidates"
            return np.empty((0, self.space.ndim))
        if model is None:
            return self._initial_points(history, n)  # extra space-filling points
        s = self.scores(history, P)
        maxU = float(s["U"].max())
        eps = self._epsilon(history)
        lo, hi = s["mu"] - self.beta * s["sd"], s["mu"] + self.beta * s["sd"]
        unclassified = float(np.mean(~((hi < eps) | (lo > -eps))))
        self.trace.append(
            {
                "round": self._round,
                "n": len(history),
                "max_U": maxU,
                "mean_U": float(s["U"].mean()),
                "epsilon": eps,
                "unclassified_fraction": unclassified,
                "pred_fail_fraction": float(np.mean(s["mu"] < 0)),
            }
        )
        if unclassified < self.tol:
            self._quiet += 1
        else:
            self._quiet = 0
        if (
            self._quiet >= self.patience
            and self._round >= self.min_rounds
            and len(history) >= self.min_evaluations
        ):
            self.converged = True
            self.stop_reason = "converged"
            return np.empty((0, self.space.ndim))
        q = max(1, min(n, self.batch_size))
        chosen: list[int] = []
        acq = s["acq"].copy()
        ell = self.diversity_scale * np.sqrt(self.space.ndim)
        explore_pts: list[np.ndarray] = []
        for _ in range(q):
            self._picks += 1
            f = self.exploration_fraction
            # deterministic quota: explore exactly floor(picks * f) times after `picks` picks
            if f > 0 and int(np.floor(self._picks * f)) > int(np.floor((self._picks - 1) * f)):
                # exploration quota: farthest pool point from everything evaluated so far
                ref = (
                    np.vstack([history.all_points(), *explore_pts, P[chosen]])
                    if (explore_pts or chosen)
                    else history.all_points()
                )
                j = int(np.argmax(_min_dist(P, ref)))
                explore_pts.append(P[[j]])
                chosen.append(j)
            else:
                j = int(np.argmax(acq))
                chosen.append(j)
            dist = np.sqrt(((P - P[j]) ** 2).sum(-1))
            acq = acq * (1.0 - np.exp(-((dist / ell) ** 2)))
            acq[j] = -np.inf
        return P[chosen]

    def _epsilon(self, history: History) -> float:
        if self.epsilon is not None:
            return float(self.epsilon)
        _, g, se = history.observed()
        se = se[np.isfinite(se) & (se > 0)]
        if se.size:
            return float(np.median(se))
        return float(max(1e-3, 0.01 * np.std(g))) if len(g) > 1 else 1e-3

    def diagnostics(self) -> dict[str, Any]:
        return {
            **super().diagnostics(),
            "convergence_rule": (
                f"unclassified fraction < {self.tol} for {self.patience} rounds "
                f"(beta={self.beta}, epsilon={self.epsilon or 'auto: median SE'})"
            ),
            "converged": self.converged,
            "trace": self.trace[-50:],
        }
