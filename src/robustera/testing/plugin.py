"""pytest plugin (auto-registered via the ``pytest11`` entry point).

Provides the ``robustera_assert`` fixture (a handle to :func:`assert_robust`) and the
``robustera`` marker for selecting robustness tests (``pytest -m robustera``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest


def pytest_configure(config: Any) -> None:
    config.addinivalue_line("markers", "robustera: robustness regression test (Robustera)")


@pytest.fixture
def robustera_assert() -> Callable[..., Any]:
    from robustera.testing import assert_robust

    return assert_robust
