"""Hard, multi-resource budgets.

A :class:`Budget` declares caps; a :class:`BudgetTracker` enforces them.

* Caps are *hard*: an evaluation is charged atomically (:meth:`BudgetTracker.try_charge`)
  *before* it starts; it is refunded only if the scenario turns out invalid. Budget
  exhaustion never raises out of a run: the phase stops and ``stop_reason`` is recorded.
* **Confirmation is reserved.** ``confirmation_evaluations`` evaluations and their
  predictions (``reserve_predictions``) are set aside at start-up and cannot be consumed by
  search. ``max_seconds`` caps the *search phases* (baseline, sweeps, search, shrink): it is
  checked before each of their evaluations, an evaluation that has started finishes, and the
  reserved confirmation always runs afterwards. Total wall time can therefore exceed
  ``max_seconds`` by one evaluation plus the confirmation.
* ``max_predictions`` also covers the natural-shift and subgroup analyses (skipped, with a
  recorded reason, when they do not fit). The only uncharged predictions are the 64-row
  model probe written into a checkpoint header (when ``checkpoint=`` is used).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict, Field, model_validator

from robustera.core.errors import BudgetExhausted


class Budget(BaseModel):
    """Resource caps for a run (search + confirmation)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_evaluations: int = Field(100, ge=1, description="Scenario evaluations on search data.")
    max_predictions: int | None = Field(
        None,
        ge=1,
        description="Total model rows predicted (search + reserved confirmation).",
    )
    max_seconds: float | None = Field(
        None, gt=0, description="Wall-clock cap for the search phases (confirmation is reserved)."
    )
    confirmation_evaluations: int = Field(
        10, ge=0, description="Evaluations reserved for confirmation on independent data."
    )
    initial_fraction: float = Field(
        0.25, gt=0, le=1, description="Fraction of search evaluations used by the initial design."
    )
    exploration_fraction: float = Field(
        0.1, ge=0, lt=1, description="Fraction of adaptive picks that are pure exploration."
    )
    shrink_evaluations: int = Field(
        0, ge=0, description="Evaluations reserved for failure shrinking (subset of search)."
    )

    @model_validator(mode="after")
    def _check(self) -> Budget:
        if self.shrink_evaluations >= self.max_evaluations:
            raise ValueError("shrink_evaluations must be smaller than max_evaluations")
        return self

    @property
    def search_evaluations(self) -> int:
        return self.max_evaluations - self.shrink_evaluations


@dataclass
class BudgetTracker:
    budget: Budget
    evaluations: int = 0
    confirm_evaluations: int = 0
    predictions: int = 0
    cache_hits: int = 0
    reserved_predictions: int = 0
    started: float = field(default_factory=time.perf_counter)
    stop_reason: str | None = None

    def reserve_predictions(self, n: int) -> None:
        """Set aside ``n`` predictions for confirmation; fail early if they cannot fit."""
        from robustera.core.errors import InvalidRunSpecError

        b = self.budget
        if b.max_predictions is not None and n > b.max_predictions:
            raise InvalidRunSpecError(
                f"max_predictions={b.max_predictions} cannot fit the confirmation reservation "
                f"of {n} predictions (confirmation_evaluations x confirmation rows)"
            )
        self.reserved_predictions = int(n)

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def remaining_evaluations(self) -> int:
        return self.budget.max_evaluations - self.evaluations

    def can_evaluate(self, n_predictions: int, confirmation: bool = False) -> bool:
        b = self.budget
        if confirmation:
            if self.confirm_evaluations >= b.confirmation_evaluations:
                self._stop("confirmation_budget")
                return False
            limit = b.max_predictions
        else:
            if self.evaluations >= b.max_evaluations:
                self._stop("max_evaluations")
                return False
            if b.max_seconds is not None and self.elapsed >= b.max_seconds:
                self._stop("max_seconds")
                return False
            limit = (
                None if b.max_predictions is None else b.max_predictions - self._unused_reserve()
            )
        if limit is not None and self.predictions + n_predictions > limit:
            self._stop("max_predictions")
            return False
        return True

    def _unused_reserve(self) -> int:
        """Reserved confirmation predictions not yet consumed."""
        per = self.reserved_predictions / max(1, self.budget.confirmation_evaluations)
        left = self.budget.confirmation_evaluations - self.confirm_evaluations
        return int(round(per * max(0, left)))

    def _stop(self, reason: str) -> None:
        self.stop_reason = self.stop_reason or reason

    def try_charge(self, n_predictions: int, confirmation: bool = False) -> bool:
        """Atomically check and charge one evaluation. Returns False (never raises) if it
        does not fit."""
        if not self.can_evaluate(n_predictions, confirmation=confirmation):
            return False
        if confirmation:
            self.confirm_evaluations += 1
        else:
            self.evaluations += 1
        self.predictions += n_predictions
        return True

    def try_charge_predictions(self, n_predictions: int) -> bool:
        """Charge predictions that are not scenario evaluations (natural-shift and subgroup
        analyses of the clean model) against ``max_predictions``; False if they do not fit.
        They run after confirmation, so no reserve is held back."""
        b = self.budget
        if b.max_predictions is not None and self.predictions + n_predictions > b.max_predictions:
            return False
        self.predictions += n_predictions
        return True

    def refund(self, n_predictions: int, confirmation: bool = False) -> None:
        """Undo a charge (used when a charged scenario turns out invalid)."""
        if confirmation:
            self.confirm_evaluations -= 1
        else:
            self.evaluations -= 1
        self.predictions -= n_predictions

    def charge(self, n_predictions: int, confirmation: bool = False) -> None:
        """Charge or raise :class:`BudgetExhausted` (low-level API; the runner uses
        :meth:`try_charge`)."""
        if not self.try_charge(n_predictions, confirmation=confirmation):
            raise BudgetExhausted(self.stop_reason or "budget")

    def snapshot(self) -> dict[str, float | int | str | None]:
        return {
            "evaluations": self.evaluations,
            "confirm_evaluations": self.confirm_evaluations,
            "predictions": self.predictions,
            "cache_hits": self.cache_hits,
            "reserved_predictions": self.reserved_predictions,
            "elapsed_seconds": round(self.elapsed, 6),
            "stop_reason": self.stop_reason,
        }
