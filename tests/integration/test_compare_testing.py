import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from robustera.core.compare import compare_models
from robustera.core.errors import InvalidRunSpecError
from robustera.testing import RobustnessAssertionError, assert_robust

SCEN = [{"operator": "gaussian_noise", "params": {"scale": [0.0, 2.0]}}]


def test_compare_identical_samples(small_clf):
    model, Xs, ys, *_ = small_clf
    dummy = DummyClassifier(strategy="most_frequent").fit(Xs, ys)
    res = compare_models(
        {"hgb": model, "dummy": dummy, "hgb2": model},
        Xs,
        ys,
        metric="accuracy",
        scenarios=SCEN,
        n_scenarios=5,
        n_boot=200,
        seed=0,
    )
    assert res.models == ["hgb", "dummy", "hgb2"] and len(res.scenarios) == 6
    # identical model on identical rows and resamples => exactly zero difference
    for row in res.pairs["hgb2 - hgb"]:
        assert row["estimate"] == 0.0 and row["lower"] == 0.0 and row["upper"] == 0.0
    assert res.summary["dummy - hgb"]["significantly_worse"] >= 1
    assert "hgb" in res.to_csv() and res.to_dict()["correction"] == "holm"
    with pytest.raises(InvalidRunSpecError):
        compare_models({"a": model}, Xs, ys, metric="accuracy", scenarios=SCEN)


def test_compare_grid_design(small_clf):
    model, Xs, ys, *_ = small_clf
    lr = LogisticRegression().fit(Xs, ys)
    res = compare_models(
        {"hgb": model, "lr": lr},
        Xs,
        ys,
        metric="auroc",
        scenarios=SCEN,
        design="grid",
        n_scenarios=3,
        n_boot=100,
    )
    assert len(res.values["lr"]) == 4


def test_assert_robust_passes_and_fails(small_clf):
    model, Xs, ys, Xc, yc = small_clf
    res = assert_robust(
        model, Xs, ys, metric="accuracy", threshold=0.5, scenarios=SCEN, budget=12, n_boot=40
    )
    assert res.decision == "pass"
    # default: the data is split in half and failures must be confirmed
    with pytest.raises(RobustnessAssertionError, match="confirmed failure"):
        assert_robust(
            model,
            Xs,
            ys,
            metric="accuracy",
            threshold=0.8,
            scenarios=[{"operator": "gaussian_noise", "params": {"scale": [2.5, 3.0]}}],
            budget=10,
            n_boot=40,
            sweep_points=0,
        )
    # split=False: exploratory check on uncorrected search intervals
    with pytest.raises(RobustnessAssertionError, match="exploratory"):
        assert_robust(
            model,
            Xs,
            ys,
            metric="accuracy",
            threshold=0.8,
            scenarios=[{"operator": "gaussian_noise", "params": {"scale": [2.5, 3.0]}}],
            budget=10,
            n_boot=40,
            sweep_points=0,
            split=False,
        )
    with pytest.raises(RobustnessAssertionError, match="already fails"):
        assert_robust(
            model,
            Xs,
            ys,
            metric="accuracy",
            threshold=0.9999,
            scenarios=SCEN,
            budget=6,
            n_boot=30,
            sweep_points=0,
        )
    with pytest.raises(RobustnessAssertionError, match="confirmed"):
        assert_robust(
            model,
            Xs,
            ys,
            confirm=(Xc, yc),
            metric="accuracy",
            threshold=0.8,
            scenarios=[{"operator": "gaussian_noise", "params": {"scale": [2.5, 3.0]}}],
            budget=10,
            n_boot=100,
            sweep_points=0,
        )


def test_pytest_plugin_fixture(robustera_assert):
    from robustera.testing import assert_robust as ar

    assert robustera_assert is ar


@pytest.mark.torch
def test_vision_pipeline_with_torch():
    torch = pytest.importorskip("torch")
    from sklearn.datasets import load_digits

    from robustera import StressTest
    from robustera.adapters.torch import TorchAdapter

    d = load_digits()
    imgs = (d.images / 16.0).astype(np.float32)
    y = d.target
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Conv2d(1, 8, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.Flatten(),
        torch.nn.Linear(8 * 64, 10),
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    xt = torch.from_numpy(imgs[:900, None])
    yt = torch.from_numpy(y[:900])
    for _ in range(60):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(xt), yt)
        loss.backward()
        opt.step()
    adapter = TorchAdapter(net, classes=list(range(10)), batch_size=128)
    res = StressTest(
        adapter,
        scenarios=[
            {"operator": "gaussian_blur", "params": {"sigma": [0.0, 2.0]}},
            {"operator": "sensor_noise", "params": {"sigma": [0.0, 0.5]}},
        ],
    ).run(
        imgs[900:1350],
        y[900:1350],
        confirm=(imgs[1350:], y[1350:]),
        metric="accuracy",
        threshold=0.8,
        budget=20,
        n_boot=50,
    )
    assert res.baseline.metrics["accuracy"] > 0.85
    assert res.atlas.n_failed > 0
    assert res.confirmation is not None
