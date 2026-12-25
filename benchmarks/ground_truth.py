"""Ground-truth validation: Robustera's end-to-end output vs analytically known answers.

Every case below plants a failure whose exact location is known in closed form (or, for
the trained model, from a 200,000-row Monte Carlo with an independent perturbation
implementation). Robustera is run end to end, through the public API, and its output is
scored against the truth:

* decision correctness (pass/fail vs the true answer);
* false confirmations: confirmed failures whose *true* margin is >= 0;
* metric accuracy: z = (measured - true) / SE_true over all search records;
* CI coverage: fraction of search-record margin intervals that contain the true margin;
* boundary location (least severe observed failure vs the true boundary);
* family-wise false-alarm rate at the exact boundary (null calibration), per searcher;
* subgroup and model-comparison tests with planted effects and planted nulls.

    python benchmarks/ground_truth.py --out benchmarks/results/ground_truth.json [--quick]

Runs offline on CPU. ``--quick`` uses fewer seeds (for CI smoke runs, not for claims).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # for `benchmarks.harness`

from robustera import StressTest, compare_models
from robustera.adapters import CallableAdapter

N = 4000  # rows per split
TAU = 0.90  # accuracy gate in the classification cases
S_STAR = math.tan(0.1 * math.pi)  # true noise boundary for the 1-D case: 0.32492
METHODS = ("afbd", "lse", "sobol", "random", "grid")


# --------------------------------------------------------------------------- truths
def acc_noise(s: float) -> float:
    """sign(x + s*z) == sign(x) for x, z ~ N(0,1): 1 - atan(s)/pi."""
    return 1.0 - math.atan(s) / math.pi


def acc_noise_mcar(s: float, r: float) -> float:
    """Masked cells predict 0 (correct half the time on balanced labels)."""
    return (1.0 - r) * acc_noise(s) + r / 2.0


def acc_brightness(d: float) -> float:
    """Constant images v ~ U(0.25, 0.75), label v > 0.5, model mean > 0.5."""
    return 1.0 - 2.0 * min(abs(d), 0.5)


# --------------------------------------------------------------------------- models
def sign_model(task: str = "classification") -> CallableAdapter:
    if task == "regression":
        return CallableAdapter(lambda X: np.asarray(X, float)[:, 0], task="regression")
    return CallableAdapter(
        lambda X: (np.asarray(X, float)[:, 0] > 0).astype(int),
        task="classification",
        classes=[0, 1],
    )


def tab_data(seed: int, n: int = N, d: int = 2) -> tuple[np.ndarray, np.ndarray]:
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, d))
    return X, (X[:, 0] > 0).astype(int)


def _scen(op: str, param: str, lo: float, hi: float, feats: list[str] | None) -> dict:
    cfg: dict[str, Any] = {"features": feats} if feats else {}
    if op == "gaussian_noise":
        cfg["bound"] = "none"
    return {"operator": op, "params": {param: [lo, hi]}, "config": cfg}


# --------------------------------------------------------------------------- scoring
def score_run(
    res: Any,
    truth: Callable[[dict], float],
    se_true: Callable[[dict], float],
    direction: str,
    tau: float,
    extra: dict | None = None,
    confirm_truth: Callable[[dict], float] | None = None,
) -> dict:
    """Score one run. ``truth`` gives the true metric on the search population;
    ``confirm_truth`` (default: ``truth``) on the confirmation population."""
    sign = 1.0 if direction == "higher" else -1.0
    ctruth = confirm_truth or truth
    se_ratio: list[float] = []
    gate = res.spec.gates[0].metric
    zs, covered, n_ci = [], 0, 0
    cov_detail: list[tuple[float, bool]] = []  # (true error rate or true loss, covered)
    wrong_sig = 0  # search records flagged significant ('fail') whose true margin >= 0
    for r in res.search_records():
        if r.status not in ("pass", "fail", "uncertain") or r.metrics.get(gate) is None:
            continue
        t = truth(r.values)
        se = se_true(r.values)
        if se > 0:
            zs.append((r.metrics[gate] - t) / se)
            if r.margin_se:
                se_ratio.append(float(r.margin_se) / se)
        tm = sign * (t - tau)
        if r.margin_lower is not None and r.margin_upper is not None:
            n_ci += 1
            hit = r.margin_lower <= tm <= r.margin_upper
            covered += hit
            cov_detail.append((round(1.0 - t if direction == "higher" else t, 6), bool(hit)))
        if r.status == "fail" and tm >= 0:
            wrong_sig += 1
    conf = res.confirmation or {"scenarios": []}
    confirmed = [e for e in conf["scenarios"] if e.get("confirmed")]
    false_conf = [e for e in confirmed if sign * (ctruth(e["values"]) - tau) >= 0]
    lsf = res.atlas.least_severe_failure
    out = {
        "decision": res.decision,
        "n_search": len(res.search_records()),
        "n_confirmed": len(confirmed),
        "family": conf.get("family_size", 0),
        "false_confirmations": len(false_conf),
        "false_confirmation_true_margins": [sign * (ctruth(e["values"]) - tau) for e in false_conf],
        "se_ratio": se_ratio,
        "z": zs,
        "ci_covered": int(covered),
        "ci_n": n_ci,
        "ci_detail": cov_detail,
        "wrong_significant_search": wrong_sig,
        "lsf_values": None if not lsf else lsf.get("values"),
        "lsf_true_margin": None if not lsf else sign * (truth(lsf["values"]) - tau),
    }
    if extra:
        out.update(extra)
    return out


def _binom_se(p: float, n: int = N) -> float:
    return math.sqrt(max(p * (1 - p), 1e-12) / n)


# --------------------------------------------------------------------------- cases
def case_noise1d(
    seed: int,
    hi: float,
    method: str = "afbd",
    budget: int = 30,
    env_hi: float | None = None,
    bound: str = "none",
    sd_h: float = 1.0,
) -> dict:
    """``env_hi``: envelope [0, env_hi] inside the space [0, hi] (default: the space).
    ``bound``: the operator's clipping mode. ``sd_h``: scale of x0 on the holdout (labels
    follow its sign), to test that the holdout is perturbed with the search split's scale."""
    env_hi = hi if env_hi is None else env_hi
    Xs, ys = tab_data(1000 + seed)
    Xh, yh = tab_data(500000 + seed)
    Xh[:, 0] *= sd_h
    scen = _scen("gaussian_noise", "scale", 0.0, hi, ["x0"])
    if bound != "none":
        scen["config"].pop("bound")  # the operator's default (clip)
    res = StressTest(sign_model(), search=method, scenarios=[scen]).run(
        Xs,
        ys,
        confirm=(Xh, yh),
        metric="accuracy",
        threshold=TAU,
        budget=budget,
        seed=seed,
        envelope={"gaussian_noise.scale": [0.0, env_hi]},
    )

    sd = float(Xs[:, 0].std())  # the reference scale every split is perturbed with

    def tr(v: dict) -> float:
        return acc_noise(v["gaussian_noise.scale"] * sd)

    def tr_h(v: dict) -> float:  # holdout population: x0 ~ N(0, sd_h^2), noise sd s * sd
        return acc_noise(v["gaussian_noise.scale"] * sd / sd_h)

    return score_run(
        res,
        tr,
        lambda v: _binom_se(tr(v)),
        "higher",
        TAU,
        {
            "truth_decision": "fail" if acc_noise(env_hi * sd / sd_h) < TAU else "pass",
            "truth_decision_population": "fail" if acc_noise(env_hi / sd_h) < TAU else "pass",
        },
        confirm_truth=tr_h,
    )


def case_noise_mcar(
    seed: int, hi_s: float, hi_r: float, method: str = "afbd", budget: int = 40
) -> dict:
    Xs, ys = tab_data(2000 + seed)
    Xh, yh = tab_data(600000 + seed)
    res = StressTest(
        sign_model(),
        search=method,
        scenarios=[
            _scen("gaussian_noise", "scale", 0.0, hi_s, ["x0"]),
            _scen("mcar", "rate", 0.0, hi_r, ["x0"]),
        ],
    ).run(
        Xs,
        ys,
        confirm=(Xh, yh),
        metric="accuracy",
        threshold=TAU,
        budget=budget,
        seed=seed,
        envelope={"gaussian_noise.scale": [0.0, hi_s], "mcar.rate": [0.0, hi_r]},
    )

    sd = float(Xs[:, 0].std())

    def tr(v: dict) -> float:
        return acc_noise_mcar(v["gaussian_noise.scale"] * sd, v["mcar.rate"])

    # boundary F1 of the run's own surrogate vs the true failure set (on a 60x60 grid)
    from benchmarks.harness import boundary_scores

    recs = [r for r in res.search_records() if r.margin is not None]
    U = np.array([r.u for r in recs])
    g = np.array([r.margin for r in recs])
    se = np.array([r.margin_se or 1e-3 for r in recs])
    gu = np.linspace(0, 1, 60)
    ref = np.array([[a, b] for a in gu for b in gu])
    lin = all(
        abs(r.u[0] * hi_s - r.values["gaussian_noise.scale"]) < 1e-9
        and abs(r.u[1] * hi_r - r.values["mcar.rate"]) < 1e-9
        for r in recs
    )
    truth_fail = np.array([acc_noise_mcar(a * hi_s * sd, b * hi_r) < TAU for a, b in ref])
    f1 = boundary_scores(U, g, se, ref, truth_fail, seed=seed)["f1"] if lin else None
    return score_run(
        res,
        tr,
        lambda v: _binom_se(tr(v)),
        "higher",
        TAU,
        {
            "truth_decision": "fail" if acc_noise_mcar(hi_s * sd, hi_r) < TAU else "pass",
            "truth_decision_population": "fail" if acc_noise_mcar(hi_s, hi_r) < TAU else "pass",
            "boundary_f1": f1,
            "u_linear": lin,
        },
    )


def case_regression(seed: int, hi: float, tau: float = 0.5) -> dict:
    r = np.random.default_rng(3000 + seed)
    Xs = r.standard_normal((N, 2))
    Xh = np.random.default_rng(700000 + seed).standard_normal((N, 2))
    res = StressTest(
        sign_model("regression"), scenarios=[_scen("gaussian_noise", "scale", 0.0, hi, ["x0"])]
    ).run(
        Xs,
        Xs[:, 0].copy(),
        confirm=(Xh, Xh[:, 0].copy()),
        metric="rmse",
        threshold=tau,
        budget=30,
        seed=seed,
        envelope={"gaussian_noise.scale": [0.0, hi]},
    )

    sd = float(Xs[:, 0].std())

    def tr(v: dict) -> float:  # rmse = s * reference sd(x0)
        return v["gaussian_noise.scale"] * sd

    return score_run(
        res,
        tr,
        lambda v: tr(v) / math.sqrt(2 * N) if tr(v) > 0 else 0.0,
        "lower",
        tau,
        {
            "truth_decision": "fail" if hi * sd > tau else "pass",
            "truth_decision_population": "fail" if hi > tau else "pass",
        },
    )


def img_data(seed: int, n: int = N) -> tuple[np.ndarray, np.ndarray]:
    v = np.random.default_rng(seed).uniform(0.25, 0.75, n).astype(np.float32)
    return np.repeat(v[:, None, None], 16, axis=1).reshape(n, 4, 4), (v > 0.5).astype(int)


def case_image(seed: int, hi: float, method: str = "afbd") -> dict:
    Xs, ys = img_data(4000 + seed)
    Xh, yh = img_data(800000 + seed)
    model = CallableAdapter(
        lambda X: (np.asarray(X, float).reshape(len(X), -1).mean(1) > 0.5).astype(int),
        task="classification",
        classes=[0, 1],
        modality="image",
    )
    res = StressTest(
        model, search=method, scenarios=[{"operator": "brightness", "params": {"delta": [-hi, hi]}}]
    ).run(
        Xs,
        ys,
        confirm=(Xh, yh),
        metric="accuracy",
        threshold=TAU,
        budget=30,
        seed=seed,
        envelope={"brightness.delta": [-hi, hi]},
    )

    def tr(v: dict) -> float:
        return acc_brightness(v["brightness.delta"])

    v_rows = Xs[:, 0, 0]
    exact_diff = max(
        (
            abs(
                r.metrics["accuracy"]
                - float(
                    np.mean(
                        (np.clip(v_rows + np.float32(r.values["brightness.delta"]), 0, 1) > 0.5)
                        == ys
                    )
                )
            )
            for r in res.search_records()
            if r.metrics.get("accuracy") is not None
        ),
        default=0.0,
    )
    regions = len(res.atlas.regions)
    signs = sorted(
        {
            int(np.sign(e["values"]["brightness.delta"]))
            for e in (res.confirmation or {"scenarios": []})["scenarios"]
            if e.get("confirmed")
        }
    )
    return score_run(
        res,
        tr,
        lambda v: _binom_se(tr(v)),
        "higher",
        TAU,
        {
            "truth_decision": "fail" if acc_brightness(hi) < TAU else "pass",
            "regions": regions,
            "confirmed_sides": signs,
            "exact_count_max_abs_diff": exact_diff,
        },
    )


A_CONF = 3.0
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(200)


def conf_truth(s: float) -> float:
    """mean_confidence of p = expit(A / (1 + x1^2)) with x1 + s z ~ N(0, 1 + s^2)."""
    return float(
        np.sum(_GH_W * expit_(A_CONF / (1 + (1 + s * s) * _GH_X**2))) / math.sqrt(2 * math.pi)
    )


def expit_(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def case_multigate(seed: int, hi: float) -> dict:
    """Two independent gates (accuracy on x0, mean_confidence on x1), both exactly at
    their thresholds at s = S*: the multi-gate construction. The search split is
    standardised exactly, so the reference scale is 1 and the truths are exact."""
    r = np.random.default_rng(8000 + seed)
    Xs = r.standard_normal((N, 2))
    Xs = (Xs - Xs.mean(0)) / Xs.std(0)
    ys = (Xs[:, 0] > 0).astype(int)
    Xh = np.random.default_rng(1_100_000 + seed).standard_normal((N, 2))
    yh = (Xh[:, 0] > 0).astype(int)

    def proba(X: np.ndarray) -> np.ndarray:
        p = expit_(A_CONF / (1 + np.asarray(X, float)[:, 1] ** 2))
        return np.c_[1 - p, p]

    m = CallableAdapter(
        lambda X: (np.asarray(X, float)[:, 0] > 0).astype(int),
        predict_proba_fn=proba,
        task="classification",
        classes=[0, 1],
        label_mode="predict",
    )
    tau_c = conf_truth(S_STAR)
    res = StressTest(m, scenarios=[_scen("gaussian_noise", "scale", 0.0, hi, ["x0", "x1"])]).run(
        Xs,
        ys,
        confirm=(Xh, yh),
        budget=30,
        seed=seed,
        gates=[
            {"metric": "accuracy", "threshold": TAU, "scale": 0.1},
            {"metric": "mean_confidence", "threshold": tau_c, "scale": 0.1},
        ],
        envelope={"gaussian_noise.scale": [0.0, hi]},
    )

    def passes(v: dict) -> bool:
        s = v["gaussian_noise.scale"]
        return acc_noise(s) >= TAU - 1e-12 and conf_truth(s) >= tau_c - 1e-12

    conf = res.confirmation or {"scenarios": []}
    confirmed = [e for e in conf["scenarios"] if e.get("confirmed")]
    return {
        "decision": res.decision,
        "n_confirmed": len(confirmed),
        "family": conf.get("family_size", 0),
        "false_confirmations": sum(passes(e["values"]) for e in confirmed),
        "truth_decision": "pass" if passes({"gaussian_noise.scale": hi}) else "fail",
    }


def case_clean_gate(seed: int, k_se: float) -> dict:
    """A model whose clean accuracy is ``TAU + k_se * SE``: the clean-baseline rule is a
    point-estimate check by design, so it fails such a model with probability about
    Phi(-k_se). Reported, not a pass/fail criterion."""
    q = 1.0 - (TAU + k_se * math.sqrt(TAU * (1 - TAU) / N))

    def make(sd: int) -> tuple[np.ndarray, np.ndarray]:
        r = np.random.default_rng(sd)
        X = r.standard_normal((N, 2))
        y = (X[:, 0] > 0).astype(int)
        return X, np.where(r.random(N) < q, 1 - y, y)

    Xs, ys = make(9000 + seed)
    Xh, yh = make(1_200_000 + seed)
    res = StressTest(
        sign_model(), scenarios=[_scen("gaussian_noise", "scale", 0.0, 1e-3, ["x0"])]
    ).run(
        Xs,
        ys,
        confirm=(Xh, yh),
        metric="accuracy",
        threshold=TAU,
        budget=12,
        seed=seed,
        envelope={"gaussian_noise.scale": [0.0, 1e-3]},
    )
    clean_fail = any("clean model fails the gate" in x for x in res.reasons)
    acc_np = float(np.mean((Xh[:, 0] > 0).astype(int) == yh))  # independent: plain numpy
    return {
        "decision": res.decision,
        "clean_fail": clean_fail,
        "holdout_acc_numpy": acc_np,
        "numpy_fail": acc_np < TAU,
    }


def case_subgroup(seed: int) -> dict:
    """Levels: a (true acc 1.0), b (0.75, real failure), c (0.85 = gate exactly: null)."""
    flips = {"a": 0.0, "b": 0.25, "c": 0.15}

    def make(s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = np.random.default_rng(s)
        X = r.standard_normal((3 * N, 2))
        grp = np.repeat(np.array(list(flips)), N)
        y = (X[:, 0] > 0).astype(int)
        flip = r.random(3 * N) < np.vectorize(flips.get)(grp)
        return X, np.where(flip, 1 - y, y), grp

    Xs, ys, gs = make(5000 + seed)
    Xh, yh, gh = make(900000 + seed)
    res = StressTest(
        sign_model(), scenarios=[_scen("gaussian_noise", "scale", 0.0, 0.05, ["x0"])]
    ).run(
        Xs,
        ys,
        confirm=(Xh, yh, {"grp": gh}),
        groups={"grp": gs},
        metric="accuracy",
        threshold=0.85,
        budget=12,
        seed=seed,
    )
    sg = res.subgroups
    conf = {r["level"]: r for r in sg.get("confirm", {}).get("subgroups", [])}
    srch = {r["level"]: r for r in sg.get("search", {}).get("subgroups", [])}
    return {
        "locked": [lv for _, lv in sg.get("locked", [])],
        "confirmed": sorted(lv for lv, r in conf.items() if r.get("significant_failure")),
        "search_significant": sorted(lv for lv, r in srch.items() if r.get("significant_failure")),
        "ci_cover": {
            lv: (r.get("lower") is not None and r["lower"] <= 1 - flips[lv] <= r["upper"])
            for lv, r in srch.items()
        },
    }


def case_compare(seed: int) -> dict:
    """A is perfect on the sign; B is A flipped on a fixed 5% of rows (truly worse in every
    scenario); C is A flipped on a different 5% (same true accuracy as B: a null pair)."""
    X, y = tab_data(6000 + seed, d=3)

    def flipped(lo: float) -> Callable[[np.ndarray], np.ndarray]:
        def f(Z: np.ndarray) -> np.ndarray:
            Z = np.asarray(Z, float)
            p = (Z[:, 0] > 0).astype(int)
            u = (Z[:, 2] * 1e4) % 1.0  # x2 is never perturbed: a fixed pseudo-random draw
            return np.where((u >= lo) & (u < lo + 0.05), 1 - p, p)

        return f

    mk = lambda f: CallableAdapter(f, task="classification", classes=[0, 1])  # noqa: E731
    scen = [_scen("gaussian_noise", "scale", 0.0, 1.0, ["x0"])]
    alt = compare_models(
        {"A": sign_model(), "B": mk(flipped(0.0))},
        X,
        y,
        metric="accuracy",
        scenarios=scen,
        n_scenarios=8,
        seed=seed,
    )
    null = compare_models(
        {"B": mk(flipped(0.0)), "C": mk(flipped(0.5))},
        X,
        y,
        metric="accuracy",
        scenarios=scen,
        n_scenarios=8,
        seed=seed,
    )
    alt_rows = alt.pairs["B - A"]
    null_rows = null.pairs["C - B"]
    return {
        "alt_significant": sum(bool(r.get("significant")) for r in alt_rows),
        "alt_n": len(alt_rows),
        "alt_wrong_direction": sum(
            bool(r.get("significant")) and r.get("difference", -1) > 0 for r in alt_rows
        ),
        "null_any_significant": any(bool(r.get("significant")) for r in null_rows),
        "null_n": len(null_rows),
    }


# ------------------------------------------------------- trained model, Monte-Carlo truth
def _gen(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, 5))
    logit = 2.0 * X[:, 0] + X[:, 1] ** 2 - 1.0 + 1.5 * X[:, 2] * X[:, 3]
    return X, (logit + 0.5 * r.standard_normal(n) > 0).astype(int)


_HGB: Any = None


def _hgb() -> Any:
    global _HGB
    if _HGB is None:
        from sklearn.ensemble import HistGradientBoostingClassifier

        _HGB = HistGradientBoostingClassifier(random_state=0).fit(*_gen(11, 20000))
    return _HGB


def hgb_truth(s: float, sd: np.ndarray | None = None, n: int = 200_000) -> float:
    """Independent implementation (own noise draw, own accuracy) on fresh population rows,
    with noise ``s * sd`` (``sd``: the run's reference scale; default the population's)."""
    X, y = _gen(99, n)
    sd = X.std(axis=0) if sd is None else sd
    Z = np.random.default_rng(12345).standard_normal(X.shape)
    return float(np.mean(_hgb().predict(X + s * sd * Z) == y))


def case_hgb(seed: int, tau: float) -> dict:
    Xs, ys = _gen(7000 + seed, N)
    Xh, yh = _gen(1_000_000 + seed, N)
    sd = Xs.std(axis=0)
    truth_grid = [(float(g), hgb_truth(float(g), sd)) for g in np.linspace(0, 1.5, 31)]
    res = StressTest(_hgb(), scenarios=[_scen("gaussian_noise", "scale", 0.0, 1.5, None)]).run(
        Xs,
        ys,
        confirm=(Xh, yh),
        metric="accuracy",
        threshold=tau,
        budget=30,
        seed=seed,
        envelope={"gaussian_noise.scale": [0.0, 1.5]},
    )
    gs = np.array([a for a, _ in truth_grid])
    ga = np.array([b for _, b in truth_grid])

    def tr(v: dict) -> float:
        return float(np.interp(v["gaussian_noise.scale"], gs, ga))

    return score_run(
        res,
        tr,
        lambda v: _binom_se(tr(v)),
        "higher",
        tau,
        {"truth_decision": "fail" if ga.min() < tau else "pass"},
    )


# --------------------------------------------------------------------------- driver
def _init_worker() -> None:
    import os

    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    except ImportError:
        pass


def _call(job: tuple[str, tuple, dict]) -> tuple[str, dict]:
    name, args, kw = job
    warnings.simplefilter("ignore")
    fn = globals()[name.split(":")[0]]
    try:
        return name, fn(*args, **kw)
    except Exception as e:  # recorded, never hidden
        return name, {"exception": f"{type(e).__name__}: {e}"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/results/ground_truth.json")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    k = 0.2 if a.quick else 1.0
    n = lambda m: max(3, int(m * k))  # noqa: E731
    hi_r = 0.10
    hi_s_null = math.tan(math.pi * (1 - (TAU - hi_r / 2) / (1 - hi_r)))  # corner exactly on gate
    jobs: list[tuple[str, tuple, dict]] = []
    for m in METHODS:
        jobs += [(f"case_noise1d:detect:{m}", (s, 0.45, m), {}) for s in range(n(20))]
        jobs += [(f"case_noise1d:null:{m}", (s, S_STAR, m), {}) for s in range(n(100))]
        jobs += [(f"case_noise1d:clear_pass:{m}", (s, 0.15, m), {}) for s in range(n(10))]
        jobs += [(f"case_noise_mcar:detect:{m}", (s, 0.6, 0.4, m), {}) for s in range(n(20))]
    jobs += [("case_noise_mcar:null:afbd", (s, hi_s_null, hi_r), {}) for s in range(n(100))]
    jobs += [("case_regression:detect", (s, 0.8), {}) for s in range(n(20))]
    jobs += [("case_regression:null", (s, 0.5), {}) for s in range(n(60))]
    jobs += [("case_image:detect", (s, 0.25), {}) for s in range(n(20))]
    jobs += [("case_image:null", (s, 0.05), {}) for s in range(n(60))]
    # non-adaptive control: separates measurement error from adaptive-selection bias
    jobs += [("case_image:null_sobol", (s, 0.05, "sobol"), {}) for s in range(n(60))]
    jobs += [("case_subgroup", (s,), {}) for s in range(n(60))]
    jobs += [("case_compare", (s,), {}) for s in range(n(60))]
    # Extension, added AFTER the main study's results were seen, to resolve its marginal or
    # failed checks with fresh seeds (1000+). Reported separately as `*_ext` rows.
    ext = range(1000, 1000 + n(300))
    jobs += [("case_noise1d:null_ext:afbd", (s, S_STAR, "afbd"), {}) for s in ext]
    jobs += [("case_regression:null_ext", (s, 0.5), {}) for s in ext]
    jobs += [("case_subgroup:ext", (s,), {}) for s in ext]
    for m in ("afbd", "lse"):
        jobs += [
            (f"case_noise1d:clear_pass_ext:{m}", (s, 0.15, m), {})
            for s in range(1000, 1000 + n(100))
        ]
    # v2 cases, fixed before the v2 study was run
    # (loop variables must not be named `k`: n() reads `k`, the quick-mode factor. A first
    # v2 run had this bug and ran 2-4.5x the planned counts)
    for k_se in (1.0, 2.0, 3.0, 4.5):  # power curve: corner true margin = -k SE (descriptive)
        acc_t = TAU - k_se * math.sqrt(TAU * (1 - TAU) / N)
        s_k = math.tan(math.pi * (1 - acc_t))
        jobs += [(f"case_noise1d:power_{k_se:g}se:afbd", (s, s_k), {}) for s in range(n(60))]
    jobs += [("case_noise1d:env_detect:afbd", (s, 0.6), {"env_hi": 0.40}) for s in range(n(60))]
    jobs += [("case_noise1d:env_null:afbd", (s, 0.6), {"env_hi": S_STAR}) for s in range(n(200))]
    jobs += [("case_noise1d:env_clear_pass:afbd", (s, 0.6), {"env_hi": 0.25}) for s in range(n(60))]
    jobs += [("case_noise1d:clip_null:afbd", (s, S_STAR), {"bound": "clip"}) for s in range(n(200))]
    jobs += [
        ("case_noise1d:hetero_null:afbd", (s, 2 * S_STAR), {"sd_h": 2.0}) for s in range(n(200))
    ]
    jobs += [("case_noise1d:hetero_detect:afbd", (s, 1.0), {"sd_h": 2.0}) for s in range(n(60))]
    jobs += [("case_multigate:null", (s, S_STAR), {}) for s in range(n(300))]
    jobs += [("case_multigate:detect", (s, 0.6), {}) for s in range(n(60))]
    for k_cg in (1.1, 3.0):
        jobs += [(f"case_clean_gate:{k_cg:g}se", (s, k_cg), {}) for s in range(n(100))]
    t0 = time.time()
    truth_grid = [(float(g), hgb_truth(float(g))) for g in np.linspace(0, 1.5, 31)]
    tau_hgb = round(truth_grid[0][1] - 0.08, 3)
    jobs += [("case_hgb", (s, tau_hgb), {}) for s in range(n(20))]
    results: dict[str, list[dict]] = {}
    import multiprocessing as mp

    # spawn (not fork): forking after BLAS/OpenMP threads start can deadlock the pool
    with ProcessPoolExecutor(
        a.workers, mp_context=mp.get_context("spawn"), initializer=_init_worker
    ) as ex:
        for name, r in ex.map(_call, jobs, chunksize=1):
            results.setdefault(name, []).append(r)
    out = {
        "constants": {
            "N": N,
            "tau": TAU,
            "s_star": S_STAR,
            "hi_s_null": hi_s_null,
            "hi_r": hi_r,
            "tau_hgb": tau_hgb,
            "quick": a.quick,
        },
        "hgb_truth_grid": truth_grid,
        "seconds": round(time.time() - t0, 1),
        "results": results,
    }
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"wrote {a.out} ({len(jobs)} runs, {out['seconds']} s)")


if __name__ == "__main__":
    main()
