from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, make_classification, make_regression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split


@pytest.fixture(scope="session")
def cancer_splits():
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.6, random_state=0, stratify=y)
    Xs, Xc, ys, yc = train_test_split(Xte, yte, test_size=0.5, random_state=1, stratify=yte)
    return Xtr, ytr, Xs, ys, Xc, yc


@pytest.fixture(scope="session")
def hgb_model(cancer_splits):
    Xtr, ytr, *_ = cancer_splits
    return HistGradientBoostingClassifier(random_state=0, max_iter=50).fit(Xtr, ytr)


@pytest.fixture(scope="session")
def logreg_model(cancer_splits):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Xtr, ytr, *_ = cancer_splits
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)


@pytest.fixture(scope="session")
def small_clf():
    X, y = make_classification(n_samples=600, n_features=5, n_informative=3, random_state=0)
    model = HistGradientBoostingClassifier(random_state=0, max_iter=30).fit(X[:300], y[:300])
    return model, X[300:450], y[300:450], X[450:], y[450:]


@pytest.fixture(scope="session")
def small_reg():
    X, y = make_regression(n_samples=400, n_features=4, noise=5.0, random_state=0)
    model = LinearRegression().fit(X[:200], y[:200])
    return model, X[200:], y[200:]


@pytest.fixture
def rng():
    return np.random.default_rng(0)
