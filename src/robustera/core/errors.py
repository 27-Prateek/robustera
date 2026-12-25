"""Typed exceptions and warnings used throughout Robustera."""

from __future__ import annotations


class RobusteraError(Exception):
    """Base class for all Robustera errors."""


class InvalidScenarioError(RobusteraError, ValueError):
    """A scenario violates its operator contract or a declared constraint."""


class InvalidRunSpecError(RobusteraError, ValueError):
    """A run specification (Python or YAML) is malformed or inconsistent."""


class AdapterError(RobusteraError, TypeError):
    """A model cannot be wrapped, or its outputs violate the adapter contract."""


class BudgetExhausted(RobusteraError):  # noqa: N818 - control-flow signal, not a failure
    """Raised internally when a hard budget cap would be exceeded."""


class ReplayMismatchError(RobusteraError):
    """Replay produced results or hashes different from the recorded manifest."""


class UnsafeOperationError(RobusteraError, PermissionError):
    """An operation requires explicit user trust (pickle loading, imports)."""


class MetricUnavailable(RobusteraError):  # noqa: N818 - signals a skip, not a crash
    """A metric cannot be computed for the given inputs (it is skipped, with a reason)."""


class RobusteraWarning(UserWarning):
    """Warnings emitted by Robustera."""
