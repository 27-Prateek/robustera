"""pytest-friendly assertions for robustness regression tests.

>>> from robustera.testing import assert_robust                    # doctest: +SKIP
>>> def test_model_tolerates_missingness(model, X, y):              # doctest: +SKIP
...     assert_robust(model, X, y, metric="f1_macro", threshold=0.8,
...                   scenarios=[{"operator": "mcar", "params": {"rate": [0, 0.3]}}],
...                   budget=30)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from robustera.api import StressTest
from robustera.core.result import RunResult


class RobustnessAssertionError(AssertionError):
    def __init__(self, message: str, result: RunResult) -> None:
        super().__init__(message)
        self.result = result


def _describe(result: RunResult, n: int = 5) -> str:
    bad = sorted(
        (r for r in result.search_records() if r.status in ("fail", "error")),
        key=lambda r: r.margin if r.margin is not None else -1e9,
    )[:n]
    lines = [
        f"  - {r.description}: margin {r.margin if r.margin is None else round(r.margin, 4)}"
        f" [{r.status}]"
        for r in bad
    ]
    return "\n".join(lines)


def assert_robust(
    model: Any,
    X: Any,
    y: Any,
    *,
    metric: str,
    threshold: float,
    scenarios: Sequence[Mapping[str, Any]] | None = None,
    budget: int = 40,
    seed: int = 0,
    confirm: Any = None,
    allow: str = "uncertain",
    split: bool = True,
    **kwargs: Any,
) -> RunResult:
    """Fail unless the run's release decision is ``pass``, and additionally on a
    *confirmed* failure anywhere in the declared scenario space (the whole space is the
    required operating envelope) or on any model error in the searched space. So it fails
    whenever ``robustera run`` on the same data would exit non-zero:
    the clean model missing the gate on either split, ``inconclusive``, ``invalid``.

    Without ``confirm`` data, ``(X, y)`` is split in half (stratified for classification,
    seeded): one half is searched, the other confirms, so the verdict rests on
    multiplicity-corrected tests on independent rows. With
    ``split=False`` the check is *exploratory*: it fails on any search scenario whose own,
    uncorrected CI lies below 0 (``allow="none"``: also on point-estimate failures), which
    can be flaky for models near the threshold.
    """
    if confirm is None and split:
        X, y, confirm, kwargs = _split_half(X, y, seed, kwargs.get("task"), kwargs)
    st = StressTest(
        model, scenarios=scenarios, **{k: kwargs.pop(k) for k in ("task", "search") if k in kwargs}
    )
    res = st.run(
        X,
        y,
        confirm=confirm,
        metric=metric,
        threshold=threshold,
        budget=budget,
        seed=seed,
        **kwargs,
    )
    if res.baseline.margin is not None and res.baseline.margin < 0:
        raise RobustnessAssertionError(
            f"clean model already fails {metric} >= {threshold}: "
            f"{res.baseline.metrics.get(metric)}",
            res,
        )
    errors = [r for r in res.search_records() if r.status == "error"]
    if errors:
        raise RobustnessAssertionError(
            f"model raised errors on {len(errors)} scenario(s) in the declared space:\n"
            + _describe(res),
            res,
        )
    if res.confirmation is not None:
        bad = [e for e in res.confirmation["scenarios"] if e["confirmed"]]
        if bad:
            raise RobustnessAssertionError(
                f"{len(bad)} confirmed failure(s):\n"
                + "\n".join(
                    f"  - {e['description']}: "
                    + (
                        f"MODEL ERROR ({e.get('note', '')})"
                        if e.get("status") == "error"
                        else f"holdout margin {e['margin']:.4g}"
                    )
                    for e in bad
                ),
                res,
            )
        _require_pass(res)
        return res
    statuses = {"fail", "error"} | ({"uncertain"} if allow == "none" else set())
    recs = [
        r for r in res.search_records() if r.status in statuses or (allow == "none" and r.failed)
    ]
    if recs:
        raise RobustnessAssertionError(
            f"{len(recs)} failing scenario(s) in the declared space (exploratory: "
            f"uncorrected search-split intervals):\n{_describe(res)}",
            res,
        )
    _require_pass(res)
    return res


def _require_pass(res: RunResult) -> None:
    if res.decision != "pass":
        raise RobustnessAssertionError(
            f"release decision is {res.decision!r}: " + "; ".join(res.reasons), res
        )


def _split_half(
    X: Any, y: Any, seed: int, task: str | None, kwargs: dict[str, Any]
) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Split ``(X, y)`` and any per-row ``groups``/``clusters`` arrays in half.

    With ``clusters`` whole clusters go to one side (so the halves are independent at the
    bootstrap unit); otherwise the split is stratified for classification."""
    from collections.abc import Mapping

    import numpy as np
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    yy = np.asarray(y)
    n = len(yy)
    idx = np.arange(n)
    clusters = kwargs.get("clusters")
    if clusters is not None:
        cl = np.asarray(clusters)
        tr, te = next(GroupShuffleSplit(1, test_size=0.5, random_state=seed).split(idx, groups=cl))
    else:
        strat = None
        if task != "regression" and yy.dtype.kind not in "fc":
            _, counts = np.unique(yy, return_counts=True)
            strat = yy if int(np.min(counts)) >= 2 else None
        tr, te = train_test_split(idx, test_size=0.5, random_state=seed, stratify=strat)

    def take(a: Any, rows: np.ndarray) -> Any:
        if hasattr(a, "iloc"):
            return a.iloc[rows]
        return np.asarray(a)[rows]

    kw = dict(kwargs)
    g = kw.get("groups")
    g_s = g_c = g
    if isinstance(g, Mapping):  # per-row arrays: split them with the rows
        g_s = {k: take(v, tr) for k, v in g.items()}
        g_c = {k: take(v, te) for k, v in g.items()}
    if g is not None:
        kw["groups"] = g_s
    c_s = c_c = None
    if clusters is not None:
        c_s, c_c = take(clusters, tr), take(clusters, te)
        kw["clusters"] = c_s
    confirm = (take(X, te), take(y, te), g_c, c_c)
    return take(X, tr), take(y, tr), confirm, kw


__all__ = ["RobustnessAssertionError", "assert_robust"]
