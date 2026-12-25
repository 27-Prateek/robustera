"""Capture of the software/hardware environment for reproducibility manifests."""

from __future__ import annotations

import os
import platform
import sys
from importlib import metadata
from typing import Any

_PACKAGES = (
    "numpy",
    "scipy",
    "scikit-learn",
    "pydantic",
    "robustera",
    "torch",
    "pandas",
    "pillow",
    "matplotlib",
)


def package_versions() -> dict[str, str]:
    out = {}
    for p in _PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            continue
    return out


def environment_info() -> dict[str, Any]:
    """Return platform, Python, CPU count and package versions (no user/host identifiers)."""
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(terse=True),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "packages": package_versions(),
    }
