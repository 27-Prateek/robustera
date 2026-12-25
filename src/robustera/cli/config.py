"""YAML run configuration: safe parsing, data loading and trusted model loading.

Security model:

* YAML is parsed with ``yaml.safe_load`` — no Python object construction, no code;
* models are built from an **allowlist** of scikit-learn estimators and trained on a
  declared split, *or* loaded from a pickle file only with ``--trust-model`` **and** a
  matching SHA-256, *or* produced by an importable factory only with ``--allow-import``;
* NumPy files are loaded with ``allow_pickle=False``.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from robustera.core.budget import Budget
from robustera.core.data import EvalData
from robustera.core.errors import InvalidRunSpecError, UnsafeOperationError
from robustera.core.evaluator import Gate
from robustera.core.runspec import ConfirmConfig, RunSpec, SearchConfig, SpaceConfig

ALLOWED_ESTIMATORS = {
    "LogisticRegression": "sklearn.linear_model",
    "RidgeClassifier": "sklearn.linear_model",
    "LinearRegression": "sklearn.linear_model",
    "Ridge": "sklearn.linear_model",
    "RandomForestClassifier": "sklearn.ensemble",
    "RandomForestRegressor": "sklearn.ensemble",
    "ExtraTreesClassifier": "sklearn.ensemble",
    "ExtraTreesRegressor": "sklearn.ensemble",
    "GradientBoostingClassifier": "sklearn.ensemble",
    "GradientBoostingRegressor": "sklearn.ensemble",
    "HistGradientBoostingClassifier": "sklearn.ensemble",
    "HistGradientBoostingRegressor": "sklearn.ensemble",
    "DecisionTreeClassifier": "sklearn.tree",
    "DecisionTreeRegressor": "sklearn.tree",
    "KNeighborsClassifier": "sklearn.neighbors",
    "KNeighborsRegressor": "sklearn.neighbors",
    "SVC": "sklearn.svm",
    "SVR": "sklearn.svm",
    "MLPClassifier": "sklearn.neural_network",
    "MLPRegressor": "sklearn.neural_network",
    "GaussianNB": "sklearn.naive_bayes",
}
ALLOWED_STEPS = {
    "SimpleImputer": "sklearn.impute",
    "StandardScaler": "sklearn.preprocessing",
    "MinMaxScaler": "sklearn.preprocessing",
    "RobustScaler": "sklearn.preprocessing",
}
SKLEARN_DATASETS = ("breast_cancer", "wine", "iris", "diabetes", "digits")


class SourceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["csv", "npz", "parquet", "sklearn"]
    path: str | None = None
    name: str | None = None
    target: str | None = None
    features: list[str] | None = None

    @model_validator(mode="after")
    def _check(self) -> SourceConfig:
        if self.type == "sklearn":
            if self.name not in SKLEARN_DATASETS:
                raise ValueError(f"sklearn dataset must be one of {SKLEARN_DATASETS}")
        elif not self.path:
            raise ValueError(f"source type {self.type!r} needs a path")
        if self.type in ("csv", "parquet") and not self.target:
            raise ValueError("csv/parquet sources need 'target' (the label column)")
        return self


class SplitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: float = Field(0.4, ge=0, lt=1)
    search: float = Field(0.3, gt=0, lt=1)
    confirm: float = Field(0.3, ge=0, lt=1)
    seed: int = 0
    stratify: bool = True

    @model_validator(mode="after")
    def _sum(self) -> SplitConfig:
        if abs(self.train + self.search + self.confirm - 1.0) > 1e-9:
            raise ValueError("split fractions must sum to 1")
        return self


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: SourceConfig | None = None
    split: SplitConfig | None = None
    train: SourceConfig | None = None
    search: SourceConfig | None = None
    confirm: SourceConfig | None = None
    groups: list[str] | None = None
    clusters: str | None = Field(
        None, description="Column with cluster ids: bootstrap resamples whole clusters."
    )
    categorical: list[str] | None = None
    immutable: list[str] | None = None

    @model_validator(mode="after")
    def _check(self) -> DataConfig:
        if self.source is None and self.search is None:
            raise ValueError("data needs either 'source' (+ split) or explicit 'search'")
        if self.source is not None and self.search is not None:
            raise ValueError("use either 'source' + 'split' or explicit split sources")
        return self


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    estimator: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    preprocess: list[str] = Field(default_factory=list)
    pickle: str | None = None
    sha256: str | None = None
    factory: str | None = Field(None, alias="import")
    args: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one(self) -> ModelConfig:
        n = sum(x is not None for x in (self.estimator, self.pickle, self.factory))
        if n != 1:
            raise ValueError("model needs exactly one of 'estimator', 'pickle' or 'import'")
        if self.estimator is not None and self.estimator not in ALLOWED_ESTIMATORS:
            raise ValueError(
                f"estimator {self.estimator!r} is not in the allowlist: "
                f"{sorted(ALLOWED_ESTIMATORS)}"
            )
        for s in self.preprocess:
            if s not in ALLOWED_STEPS:
                raise ValueError(f"preprocess step {s!r} not in {sorted(ALLOWED_STEPS)}")
        if self.pickle is not None and not self.sha256:
            raise ValueError("pickle models require 'sha256' (integrity pinning)")
        return self


class RunConfig(BaseModel):
    """Top-level YAML document."""

    model_config = ConfigDict(extra="forbid")

    task: Literal["classification", "regression"]
    data: DataConfig
    model: ModelConfig | None = None
    models: dict[str, ModelConfig] | None = None
    gates: list[Gate]
    metrics: list[str] | None = None
    scenarios: list[dict[str, Any]]
    constraints: list[dict[str, Any]] = Field(default_factory=list)
    budget: Budget = Field(default_factory=Budget)
    search: SearchConfig = Field(default_factory=SearchConfig)
    confirm: ConfirmConfig = Field(default_factory=ConfirmConfig)
    seed: int = 0
    n_boot: int = 200
    sweep_points: int = 5
    envelope: dict[str, Any] | None = None
    min_subgroup_support: int = 30
    level: float = Field(0.95, gt=0.5, lt=1)
    shrink_targets: int = Field(3, ge=0)
    block_size: int | None = Field(None, ge=2)
    track_memory: bool = False
    surrogate: Literal["auto", "gp", "forest"] = "auto"
    cost_source: Literal["estimated", "measured"] = "estimated"
    atlas_alpha: float = Field(0.05, gt=0, lt=0.5)
    output: str = "robustera_runs/run"
    reports: list[Literal["html", "json", "csv", "tex", "pdf"]] = Field(
        default_factory=lambda: ["html", "json", "csv"]  # type: ignore[arg-type]
    )

    @model_validator(mode="after")
    def _model(self) -> RunConfig:
        if self.model is None and not self.models:
            raise ValueError("config needs 'model' (or 'models' for comparison)")
        return self

    def run_spec(self) -> RunSpec:
        return RunSpec(
            task=self.task,
            gates=self.gates,
            metrics=self.metrics,
            space=SpaceConfig(steps=self.scenarios, constraints=self.constraints),
            budget=self.budget,
            search=self.search,
            confirm=self.confirm,
            seed=self.seed,
            n_boot=self.n_boot,
            sweep_points=self.sweep_points,
            envelope=self.envelope,
            min_subgroup_support=self.min_subgroup_support,
            level=self.level,
            shrink_targets=self.shrink_targets,
            block_size=self.block_size,
            track_memory=self.track_memory,
            surrogate=self.surrogate,
            cost_source=self.cost_source,
            atlas_alpha=self.atlas_alpha,
            categorical=self.data.categorical,
            immutable=self.data.immutable,
        )


def load_config(path: str | Path) -> tuple[RunConfig, Path]:
    p = Path(path)
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise InvalidRunSpecError(f"invalid YAML in {p}: {e}") from None
    if not isinstance(raw, dict):
        raise InvalidRunSpecError(f"{p}: top level must be a mapping")
    return RunConfig.model_validate(raw), p.resolve().parent


# ---------------------------------------------------------------------------- data
def _read_csv(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        raise InvalidRunSpecError(f"{path} is empty")
    header, body = rows[0], rows[1:]
    cols: dict[str, np.ndarray] = {}
    for j, name in enumerate(header):
        raw = [r[j] if j < len(r) else "" for r in body]
        try:
            cols[name] = np.array(
                [float(v) if v.strip() not in ("", "NA", "nan", "NaN") else np.nan for v in raw],
                dtype=float,
            )
        except ValueError:
            cols[name] = np.array(
                [v if v.strip() not in ("", "NA") else None for v in raw], dtype=object
            )
    return header, cols


def load_source(src: SourceConfig, base: Path) -> tuple[Any, np.ndarray, list[str] | None]:
    """Return ``(X, y, feature_names)``; X is a column mapping or a 2-D array."""
    if src.type == "sklearn":
        from sklearn import datasets

        loader = getattr(datasets, f"load_{src.name}")
        b = loader()
        return (
            np.asarray(b.data, dtype=float),
            np.asarray(b.target),
            [
                str(n)
                for n in getattr(b, "feature_names", [f"x{i}" for i in range(b.data.shape[1])])
            ],
        )
    assert src.path is not None
    path = (base / src.path) if not Path(src.path).is_absolute() else Path(src.path)
    if not path.exists():
        raise InvalidRunSpecError(f"data file not found: {path}")
    if src.type == "npz":
        with np.load(path, allow_pickle=False) as z:
            if "X" not in z or "y" not in z:
                raise InvalidRunSpecError(f"{path} must contain arrays 'X' and 'y'")
            X, y = z["X"], z["y"]
        return X, y, src.features
    if src.type == "parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as e:  # pragma: no cover - optional
            raise InvalidRunSpecError("parquet needs `pip install robustera[parquet]`") from e
        table = pq.read_table(path)
        cols = {
            n: np.asarray(table.column(n).to_numpy(zero_copy_only=False))
            for n in table.column_names
        }
        header = list(cols)
    else:
        header, cols = _read_csv(path)
    assert src.target is not None
    if src.target not in cols:
        raise InvalidRunSpecError(f"target column {src.target!r} not in {path}")
    feats = src.features or [h for h in header if h != src.target]
    missing = [f for f in feats if f not in cols]
    if missing:
        raise InvalidRunSpecError(f"feature columns {missing} not in {path}")
    y = cols[src.target]
    return {f: cols[f] for f in feats}, y, feats


def _subset(X: Any, idx: np.ndarray) -> Any:
    if isinstance(X, dict):
        return {k: v[idx] for k, v in X.items()}
    return X[idx]


Split = tuple[Any, ...]  # (X, y, feature_names[, cluster_ids])


def load_data(cfg: RunConfig, base: Path) -> dict[str, Split]:
    """Return train/search/confirm splits as ``(X, y, feature_names)``.

    With ``data.clusters`` the cluster-id column is removed from the features of every
    split (it is not a model input and must not be perturbed) and its values are appended
    as a fourth element."""
    out = _load_splits(cfg, base)
    col = cfg.data.clusters
    if col is None:
        return out
    for k, (X, y, names) in list(out.items()):
        if not isinstance(X, dict) or col not in X:
            raise InvalidRunSpecError(
                f"clusters column {col!r} not found (needs a csv/parquet source that has it)"
            )
        X = dict(X)
        ids = np.asarray(X.pop(col))
        out[k] = (X, y, [n for n in (names or list(X)) if n != col], ids)
    return out


def _load_splits(cfg: RunConfig, base: Path) -> dict[str, Split]:
    d = cfg.data
    out: dict[str, Split] = {}
    if d.source is not None:
        X, y, names = load_source(d.source, base)
        split = d.split or SplitConfig()
        from sklearn.model_selection import train_test_split

        n = len(y)
        idx = np.arange(n)
        strat = y if (split.stratify and cfg.task == "classification") else None
        rest_frac = split.search + split.confirm
        if split.train > 0:
            tr, rest = train_test_split(
                idx, test_size=rest_frac, random_state=split.seed, stratify=strat
            )
            out["train"] = (_subset(X, tr), y[tr], names)
        else:
            rest = idx
        if split.confirm > 0:
            s_strat = None if strat is None else y[rest]
            se, co = train_test_split(
                rest,
                test_size=split.confirm / rest_frac,
                random_state=split.seed + 1,
                stratify=s_strat,
            )
            out["confirm"] = (_subset(X, co), y[co], names)
        else:
            se = rest
        out["search"] = (_subset(X, se), y[se], names)
        return out
    for k in ("train", "search", "confirm"):
        src = getattr(d, k)
        if src is not None:
            out[k] = load_source(src, base)
    return out


def to_eval(
    split: Split,
    name: str,
    groups: list[str] | None,
    clusters: str | None = None,
) -> EvalData:
    X, y, names = split[0], split[1], split[2]
    cl = split[3] if len(split) > 3 else None
    if cl is None and clusters is not None:
        if not isinstance(X, dict) or clusters not in X:
            raise InvalidRunSpecError(
                f"clusters column {clusters!r} not found (needs a csv/parquet source)"
            )
        X = dict(X)
        cl = np.asarray(X.pop(clusters))
        names = [n for n in (names or []) if n != clusters] or None
    return EvalData.build(
        X,
        y,
        groups=groups,
        clusters=cl,
        name=name,
        feature_names=None if isinstance(X, dict) else names,
    )


# ---------------------------------------------------------------------------- models
def build_model(
    mc: ModelConfig,
    base: Path,
    train: Split | None,
    *,
    trust_model: bool = False,
    allow_import: bool = False,
) -> Any:
    if mc.estimator is not None:
        if train is None:
            raise InvalidRunSpecError("estimator models need a training split (data.split.train)")
        from sklearn.pipeline import make_pipeline

        est_cls = getattr(importlib.import_module(ALLOWED_ESTIMATORS[mc.estimator]), mc.estimator)
        steps = [getattr(importlib.import_module(ALLOWED_STEPS[s]), s)() for s in mc.preprocess]
        est = est_cls(**mc.params)
        model = make_pipeline(*steps, est) if steps else est
        X, y = train[0], train[1]
        Xtr = (
            np.column_stack([np.asarray(v, dtype=float) for v in X.values()])
            if isinstance(X, dict)
            else X
        )
        return model.fit(Xtr, y)
    if mc.pickle is not None:
        path = (base / mc.pickle) if not Path(mc.pickle).is_absolute() else Path(mc.pickle)
        if not trust_model:
            raise UnsafeOperationError(
                "loading a pickled model can execute arbitrary code; re-run with "
                "--trust-model if you trust this file"
            )
        if not path.exists():
            raise InvalidRunSpecError(f"model file not found: {path}")
        # read once, hash those exact bytes, then deserialise them (no TOCTOU window)
        payload = path.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != (mc.sha256 or "").lower():
            raise UnsafeOperationError(f"SHA-256 mismatch for {path}: {digest}")
        import pickle

        return pickle.loads(payload)  # noqa: S301 - explicitly trusted and hash-pinned
    assert mc.factory is not None
    if not allow_import:
        raise UnsafeOperationError(
            "importing a model factory executes code; re-run with --allow-import"
        )
    mod_name, _, attr = mc.factory.partition(":")
    if not mod_name or not attr:
        raise InvalidRunSpecError("import must look like 'package.module:function'")
    fn = getattr(importlib.import_module(mod_name), attr)
    return fn(**mc.args)


def bundle_config(cfg: RunConfig, base: Path, out_dir: Path) -> str:
    """YAML of the *effective* config (CLI overrides applied) for an evidence bundle.

    Relative file paths are rewritten relative to ``out_dir`` so the bundle's copy can be
    replayed in place (``robustera replay BUNDLE``) without recording absolute paths.
    They are written with forward slashes, so a bundle made on Windows replays elsewhere."""
    import os
    from pathlib import PurePosixPath

    def rel(p: str | None) -> str | None:
        if p is None or Path(p).is_absolute() or PurePosixPath(p).is_absolute():
            return p
        return Path(os.path.relpath(base / p, out_dir.resolve())).as_posix()

    doc = cfg.model_dump(mode="json", by_alias=True, exclude_none=True)
    data = doc.get("data", {})
    for key in ("source", "train", "search", "confirm"):
        if isinstance(data.get(key), dict) and "path" in data[key]:
            data[key]["path"] = rel(data[key]["path"])
    models = [doc["model"]] if "model" in doc else list((doc.get("models") or {}).values())
    for m in models:
        if "pickle" in m:
            m["pickle"] = rel(m["pickle"])
    doc["output"] = "."
    return yaml.safe_dump(doc, sort_keys=False)
