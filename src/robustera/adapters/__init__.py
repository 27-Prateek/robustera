"""Model adapters: a uniform, validated interface over frozen models."""

from __future__ import annotations

from typing import Any

from robustera.adapters.base import (
    BaseAdapter,
    Capabilities,
    ModelAdapter,
    Predictions,
    Task,
)
from robustera.adapters.function import CallableAdapter
from robustera.adapters.sklearn import SklearnAdapter
from robustera.core.errors import AdapterError


def wrap_model(model: Any, task: Task | None = None, **kwargs: Any) -> BaseAdapter:
    """Return an adapter for ``model``.

    * existing adapters are returned unchanged;
    * ``torch.nn.Module`` -> :class:`~robustera.adapters.torch.TorchAdapter`;
    * objects with ``predict`` -> :class:`SklearnAdapter`;
    * plain callables -> :class:`CallableAdapter` (requires ``task``).
    """
    if isinstance(model, BaseAdapter):
        return model
    mod = type(model).__module__
    if mod.startswith("torch") or any(
        c.__module__.startswith("torch.nn") for c in type(model).__mro__[1:]
    ):
        from robustera.adapters.torch import TorchAdapter

        return TorchAdapter(model, task=task or "classification", **kwargs)
    if hasattr(model, "predict"):
        return SklearnAdapter(model, task=task, **kwargs)
    if callable(model):
        if task is None:
            raise AdapterError("wrapping a callable requires task=")
        return CallableAdapter(model, task=task, **kwargs)
    raise AdapterError(f"cannot wrap object of type {type(model).__name__}")


__all__ = [
    "BaseAdapter",
    "CallableAdapter",
    "Capabilities",
    "ModelAdapter",
    "Predictions",
    "SklearnAdapter",
    "Task",
    "wrap_model",
]
