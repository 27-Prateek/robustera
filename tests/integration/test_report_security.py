"""HTML escaping, no-script policy and secrets hygiene."""

import numpy as np
import pytest

from robustera import StressTest

try:
    import pandas as pd
except ImportError:  # pandas is optional: the minimal-install CI job runs without it
    pd = None

requires_pandas = pytest.mark.skipif(pd is None, reason="needs pandas")


XSS = '<script>alert("x")</script>'


@requires_pandas
def test_user_strings_are_escaped():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({XSS: rng.normal(size=300), "b": rng.normal(size=300)})
    y = (df[XSS] > 0).astype(int).to_numpy()
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression().fit(df[:150], y[:150])
    res = StressTest(
        m,
        scenarios=[
            {
                "operator": "gaussian_noise",
                "name": XSS,
                "config": {"features": [XSS]},
                "params": {"scale": [0, 3]},
            }
        ],
    ).run(df[150:], y[150:], metric="accuracy", threshold=0.9, budget=12, n_boot=30)
    html = res.export("/dev/null") if False else None
    from robustera.reporting.html import render_html

    html = render_html(res)
    assert "<script" not in html
    assert "&lt;script&gt;" in html
    assert "Content-Security-Policy" in html and "default-src 'none'" in html
    del html


def test_report_contains_no_raw_rows_or_host_identifiers(small_clf):
    import getpass
    import socket

    model, Xs, ys, *_ = small_clf
    res = StressTest(model, scenarios=[{"operator": "mcar", "params": {"rate": [0, 0.5]}}]).run(
        Xs, ys, metric="accuracy", threshold=0.5, budget=10, n_boot=30
    )
    js = res.to_json()
    assert f"{Xs[0, 0]!r}" not in js  # raw sample values are not exported
    assert socket.gethostname() not in js
    user = getpass.getuser()
    if len(user) > 3:
        assert user not in js
