import numpy as np
import pytest

from robustera.core.data import EvalData, ImageArray, Table, TabularSchema, take_eval
from robustera.core.errors import InvalidRunSpecError

try:
    import pandas as pd
except ImportError:  # pandas is optional: the minimal-install CI job runs without it
    pd = None

requires_pandas = pytest.mark.skipif(pd is None, reason="needs pandas")


def test_numpy_roundtrip_and_copy_on_write():
    X = np.arange(12, dtype=float).reshape(4, 3)
    t = Table.from_input(X)
    assert t.names == ["x0", "x1", "x2"]
    np.testing.assert_array_equal(t.to_model_input(), X)
    t2 = t.with_columns({"x0": np.zeros(4)})
    assert t["x0"][1] == 3.0  # original untouched
    assert t2["x1"] is t["x1"]  # unchanged column shared
    X[0, 0] = 99  # user data mutation does not leak in
    assert t["x0"][0] == 0.0


@requires_pandas
def test_pandas_roundtrip_preserves_dtypes():
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0],
            "b": pd.Categorical(["x", "y", "x"]),
            "c": ["u", "v", "w"],
            "d": [1, 2, 3],
        }
    )
    t = Table.from_input(df)
    out = t.to_model_input()
    assert list(out.columns) == ["a", "b", "c", "d"]
    assert str(out["b"].dtype) == "category"
    assert out["d"].dtype.kind == "i"
    t2 = t.with_columns({"d": np.array([1.0, np.nan, 3.0])})
    out2 = t2.to_model_input()
    assert np.isnan(out2["d"][1])


@requires_pandas
def test_schema_infer_and_hints():
    df = pd.DataFrame({"a": [1.0, 2.0, 5.0], "b": ["x", "y", "x"], "id": [1, 2, 3]})
    s = TabularSchema.infer(Table.from_input(df), immutable=["id"])
    assert s["a"].kind == "numeric" and s["a"].lower == 1.0 and s["a"].upper == 5.0
    assert s["b"].kind == "categorical" and s["b"].categories == ("x", "y")
    assert s.mutable() == ["a", "b"]
    with pytest.raises(InvalidRunSpecError):
        TabularSchema.infer(Table.from_input(df), categorical=["nope"])


def test_schema_validation():
    from robustera.core.data import FeatureSpec

    with pytest.raises(ValueError):
        FeatureSpec(name="a", kind="numeric", categories=("x",))
    with pytest.raises(ValueError):
        FeatureSpec(name="a", lower=2, upper=1)
    with pytest.raises(ValueError):
        TabularSchema(features=(FeatureSpec(name="a"), FeatureSpec(name="a")))


def test_fingerprint_sensitivity():
    X = np.random.default_rng(0).normal(size=(20, 3))
    a = EvalData.build(X, np.arange(20) % 2)
    b = EvalData.build(X.copy(), np.arange(20) % 2)
    assert a.fingerprint() == b.fingerprint()
    X2 = X.copy()
    X2[3, 1] += 1e-9
    assert EvalData.build(X2, np.arange(20) % 2).fingerprint() != a.fingerprint()
    c = EvalData.build(X, (np.arange(20) + 1) % 2)
    assert c.fingerprint() != a.fingerprint()


def test_evaldata_validation_and_groups():
    X = np.zeros((5, 2))
    with pytest.raises(InvalidRunSpecError):
        EvalData.build(X, np.zeros(4))
    with pytest.raises(InvalidRunSpecError):
        EvalData.build(np.zeros((0, 2)))
    d = EvalData.build(X, np.zeros(5), groups=["x1"])
    assert "x1" in d.groups
    with pytest.raises(InvalidRunSpecError):
        EvalData.build(X, np.zeros(5), groups=["zz"])
    sub = take_eval(d, np.array([0, 0, 1]))
    assert sub.n_rows == 3 and len(sub.y) == 3


def test_image_array_conventions():
    imgs = np.random.default_rng(0).integers(0, 256, size=(4, 8, 8, 3), dtype=np.uint8)
    a = ImageArray(imgs)
    assert a.is_uint8 and a.as_float().max() <= 1.0
    back = a.from_float(a.as_float())
    np.testing.assert_array_equal(back.images, imgs)
    with pytest.raises(InvalidRunSpecError):
        ImageArray(np.full((2, 4, 4), 3.0))
    d = EvalData.build(imgs, np.zeros(4))
    assert isinstance(d.X, ImageArray)


def test_missing_mask_object_columns():
    t = Table.from_input({"a": np.array([1.0, np.nan]), "b": np.array(["x", None], dtype=object)})
    np.testing.assert_array_equal(t.missing_mask(), [[False, False], [True, True]])
