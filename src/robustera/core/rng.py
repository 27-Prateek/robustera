"""Deterministic random-number management.

Every stochastic decision in Robustera derives from a root seed through
:class:`numpy.random.SeedSequence` keyed by a stable string, so that a scenario
evaluated twice (or replayed on another machine) receives the same stream
independently of evaluation order.
"""

from __future__ import annotations

import hashlib

import numpy as np


def stable_int(key: str) -> int:
    """Map a string to a stable 64-bit unsigned integer (platform independent)."""
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def derive_rng(seed: int, *keys: str | int) -> np.random.Generator:
    """Return a generator derived from ``seed`` and a tuple of keys.

    The derivation does not depend on global state or call order.
    """
    entropy = [int(seed) & 0xFFFFFFFFFFFFFFFF]
    entropy.extend(stable_int(str(k)) for k in keys)
    return np.random.default_rng(np.random.SeedSequence(entropy))


def derive_seed(seed: int, *keys: str | int) -> int:
    """Return a derived integer seed in ``[0, 2**32)``."""
    return int(derive_rng(seed, *keys).integers(0, 2**32 - 1))
