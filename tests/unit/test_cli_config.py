"""CLI config loading: validation errors, data sources, model gates (raises coverage of
error paths that guard the CLI's exit-code contract)."""

import pickle

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from robustera.cli.config import (
    RunConfig,
    build_model,
    bundle_config,
    load_config,
    load_data,
    to_eval,
)
from robustera.core.errors import InvalidRunSpecError, UnsafeOperationError

BASE = {
    "task": "classification",
    "data": {
        "source": {"type": "sklearn", "name": "breast_cancer"},
        "split": {"train": 0.4, "search": 0.3, "confirm": 0.3},
    },
    "model": {"estimator": "LogisticRegression", "params": {"max_iter": 2000}},
    "gates": [{"metric": "accuracy", "threshold": 0.9}],
    "scenarios": [{"operator": "mcar", "params": {"rate": [0, 0.5]}}],
}


def cfg(**over):
    d = yaml.safe_load(yaml.safe_dump(BASE))
    for k, v in over.items():
        d[k] = v
    return d


@pytest.mark.parametrize(
    ("bad", "msg"),
    [
        ({"data": {"source": {"type": "sklearn", "name": "nope"}}}, "sklearn dataset"),
        ({"data": {"source": {"type": "csv"}}}, "needs a path"),
        ({"data": {"source": {"type": "csv", "path": "x.csv"}}}, "need 'target'"),
        (
            {
                "data": {
                    "source": {"type": "sklearn", "name": "iris"},
                    "split": {"train": 0.5, "search": 0.5, "confirm": 0.5},
                }
            },
            "sum to 1",
        ),
        ({"data": {}}, "either 'source'"),
        (
            {
                "data": {
                    "source": {"type": "sklearn", "name": "iris"},
                    "search": {"type": "sklearn", "name": "iris"},
                }
            },
            "either 'source'",
        ),
        ({"model": {"estimator": "os.system"}}, "allowlist"),
        ({"model": {"estimator": "LogisticRegression", "preprocess": ["Evil"]}}, "preprocess"),
        ({"model": {"pickle": "m.pkl"}}, "sha256"),
        (
            {"model": {"estimator": "LogisticRegression", "pickle": "m.pkl", "sha256": "a"}},
            "exactly one",
        ),
        ({"model": None}, "needs 'model'"),
        ({"unknown_key": 1}, "Extra inputs"),
    ],
)
def test_config_validation_errors(bad, msg):
    with pytest.raises(ValidationError, match=msg):
        RunConfig.model_validate(cfg(**bad))


def test_load_config_rejects_bad_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(InvalidRunSpecError, match="invalid YAML"):
        load_config(p)
    p.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(InvalidRunSpecError, match="mapping"):
        load_config(p)


def _csv(tmp_path, rows, name="d.csv"):
    p = tmp_path / name
    p.write_text("\n".join(",".join(map(str, r)) for r in rows) + "\n", encoding="utf-8")
    return p


def test_csv_with_categorical_missing_and_clusters(tmp_path):
    rng = np.random.default_rng(0)
    rows = [["x1", "x2", "city", "site", "y"]]
    for i in range(200):
        rows.append(
            [
                round(rng.normal(), 4),
                "NA" if i % 17 == 0 else round(rng.normal(), 4),
                ["a", "b", ""][i % 3],
                f"site{i % 10}",  # string cluster ids
                i % 2,
            ]
        )
    _csv(tmp_path, rows)
    c = RunConfig.model_validate(
        cfg(
            data={
                "source": {"type": "csv", "path": "d.csv", "target": "y"},
                "split": {"train": 0.0, "search": 0.5, "confirm": 0.5, "stratify": False},
                "categorical": ["city"],
                "clusters": "site",
            }
        )
    )
    splits = load_data(c, tmp_path)
    assert "train" not in splits
    X, y, names, ids = splits["search"]
    assert "site" not in X and "site" not in names  # not a model feature
    assert X["city"].dtype == object and None in X["city"].tolist()
    assert np.isnan(X["x2"]).any()
    ev = to_eval(splits["search"], "search", None, "site")
    assert ev.clusters is not None and len(ev.clusters) == len(y)
    assert "site" not in ev.X.names
    bad = RunConfig.model_validate(
        cfg(data={"source": {"type": "csv", "path": "d.csv", "target": "y"}, "clusters": "nope"})
    )
    with pytest.raises(InvalidRunSpecError, match="clusters column"):
        load_data(bad, tmp_path)


def test_csv_errors(tmp_path):
    (tmp_path / "e.csv").write_text("", encoding="utf-8")
    _csv(tmp_path, [["a", "y"], [1, 0], [2, 1]], "ok.csv")
    for src, msg in [
        ({"type": "csv", "path": "missing.csv", "target": "y"}, "not found"),
        ({"type": "csv", "path": "e.csv", "target": "y"}, "empty"),
        ({"type": "csv", "path": "ok.csv", "target": "zz"}, "target column"),
        ({"type": "csv", "path": "ok.csv", "target": "y", "features": ["q"]}, "feature columns"),
    ]:
        c = RunConfig.model_validate(
            cfg(
                data={"source": src},
            )
        )
        with pytest.raises(InvalidRunSpecError, match=msg):
            load_data(c, tmp_path)


def test_npz_and_explicit_splits(tmp_path):
    rng = np.random.default_rng(0)
    for name in ("tr", "se", "co"):
        X = rng.normal(size=(60, 3))
        np.savez(tmp_path / f"{name}.npz", X=X, y=(X[:, 0] > 0).astype(int))
    np.savez(tmp_path / "bad.npz", A=np.zeros(3))
    c = RunConfig.model_validate(
        cfg(
            data={
                "train": {"type": "npz", "path": "tr.npz"},
                "search": {"type": "npz", "path": "se.npz"},
                "confirm": {"type": "npz", "path": "co.npz"},
            }
        )
    )
    s = load_data(c, tmp_path)
    assert set(s) == {"train", "search", "confirm"} and s["search"][0].shape == (60, 3)
    m = build_model(c.model, tmp_path, s["train"])
    assert m.predict(s["search"][0]).shape == (60,)
    c2 = RunConfig.model_validate(cfg(data={"search": {"type": "npz", "path": "bad.npz"}}))
    with pytest.raises(InvalidRunSpecError, match="'X' and 'y'"):
        load_data(c2, tmp_path)
    with pytest.raises(InvalidRunSpecError, match="training split"):
        build_model(c.model, tmp_path, None)


def test_pickle_and_import_gates(tmp_path):
    import hashlib

    from sklearn.dummy import DummyClassifier

    m = DummyClassifier().fit([[0], [1]], [0, 1])
    blob = pickle.dumps(m)
    (tmp_path / "m.pkl").write_bytes(blob)
    good = hashlib.sha256(blob).hexdigest()
    mc = RunConfig.model_validate(cfg(model={"pickle": "m.pkl", "sha256": good})).model
    with pytest.raises(UnsafeOperationError, match="trust-model"):
        build_model(mc, tmp_path, None)
    assert build_model(mc, tmp_path, None, trust_model=True).predict([[0]]).shape == (1,)
    bad = RunConfig.model_validate(cfg(model={"pickle": "m.pkl", "sha256": "f" * 64})).model
    with pytest.raises(UnsafeOperationError, match="SHA-256 mismatch"):
        build_model(bad, tmp_path, None, trust_model=True)
    gone = RunConfig.model_validate(cfg(model={"pickle": "no.pkl", "sha256": good})).model
    with pytest.raises(InvalidRunSpecError, match="not found"):
        build_model(gone, tmp_path, None, trust_model=True)
    imp = RunConfig.model_validate(cfg(model={"import": "sklearn.dummy:DummyClassifier"})).model
    with pytest.raises(UnsafeOperationError, match="allow-import"):
        build_model(imp, tmp_path, None)
    assert build_model(imp, tmp_path, None, allow_import=True) is not None
    badimp = RunConfig.model_validate(cfg(model={"import": "sklearn.dummy"})).model
    with pytest.raises(InvalidRunSpecError, match=r"package\.module:function"):
        build_model(badimp, tmp_path, None, allow_import=True)


def test_bundle_config_rewrites_relative_paths(tmp_path):
    c = RunConfig.model_validate(
        cfg(
            data={"source": {"type": "csv", "path": "data/d.csv", "target": "y"}},
            model={"pickle": "/abs/m.pkl", "sha256": "a" * 64},
            block_size=5,
            level=0.9,
        )
    )
    out = tmp_path / "runs" / "r"
    out.mkdir(parents=True)
    doc = yaml.safe_load(bundle_config(c, tmp_path, out))
    assert doc["data"]["source"]["path"] == "../../data/d.csv"
    assert doc["model"]["pickle"] == "/abs/m.pkl" and doc["output"] == "."
    spec = RunConfig.model_validate(doc).run_spec()
    assert spec.block_size == 5 and spec.level == 0.9
