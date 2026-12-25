"""Search strategies over scenario spaces."""

from robustera.search import adaptive as _adaptive  # noqa: F401  (registers lse, afbd)
from robustera.search.adaptive import AFBDSearch, LSESearch
from robustera.search.base import (
    SEARCHERS,
    GridSearch,
    History,
    RandomSearch,
    Searcher,
    SobolSearch,
    register_searcher,
)
from robustera.search.shrink import ShrinkResult, shrink_failure
from robustera.search.surrogates import ForestSurrogate, GPSurrogate, make_surrogate

__all__ = [
    "SEARCHERS",
    "AFBDSearch",
    "ForestSurrogate",
    "GPSurrogate",
    "GridSearch",
    "History",
    "LSESearch",
    "RandomSearch",
    "Searcher",
    "ShrinkResult",
    "SobolSearch",
    "make_surrogate",
    "register_searcher",
    "shrink_failure",
]
