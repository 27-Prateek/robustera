"""Executes the metric snippet of docs/extending.md and uses the metric in a gate."""

import re
from pathlib import Path

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

DOC = Path(__file__).resolve().parents[2] / "docs" / "extending.md"


def test_custom_metric_snippet():
    from robustera import StressTest
    from robustera.metrics.registry import METRICS

    code = re.findall(r"```python\n(.*?)```", DOC.read_text(encoding="utf-8"), flags=re.S)[0]
    if "top2_error" not in METRICS:
        exec(compile(code, "extending-metric", "exec"), {})
    X, y = load_iris(return_X_y=True)
    Xtr, Xs, ytr, ys = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
    m = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
    res = StressTest(
        m, scenarios=[{"operator": "gaussian_noise", "params": {"scale": [0.0, 1.0]}}]
    ).run(Xs, ys, metric="top2_error", threshold=0.2, budget=8, seed=0, sweep_points=0)
    assert 0.0 <= res.baseline.metrics["top2_error"] <= 0.2
