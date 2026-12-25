"""Executes the README's code snippets so the documentation cannot silently rot."""

import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[2] / "README.md"


def _python_blocks() -> list[str]:
    return re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), flags=re.S)


@pytest.mark.slow
def test_readme_quickstart_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code = _python_blocks()[0]
    ns: dict = {}
    exec(compile(code, "README-quickstart", "exec"), ns)
    assert (tmp_path / "report.html").exists()
    assert (tmp_path / "run_bundle" / "manifest.json").exists()
    assert ns["report"].summary()["evaluations"] > 0


def test_readme_pytest_snippet(cancer_splits):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    code = _python_blocks()[1]
    ns: dict = {}
    exec(compile(code, "README-pytest", "exec"), ns)
    from robustera.testing import assert_robust

    Xtr, ytr, Xs, ys, Xc, yc = cancer_splits
    # the model must handle NaN: without an imputer every MCAR scenario is a model error,
    # which Robustera (correctly) counts as a failure
    model = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=3000))
    model.fit(Xtr, ytr)
    ns["test_tolerates_mild_missingness"](assert_robust, model, (Xs, ys), (Xc, yc))
