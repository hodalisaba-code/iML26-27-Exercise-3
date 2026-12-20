"""Calibration: every method must reproduce the toy examples of the Week 5 and Week 6 slides.

These run before any real data is used, so that a surprising result on real data can be attributed to the
method and not to a bug in the implementation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

from iml_feature_importance.importance import ConditionalSampler, cfi_rows, loco_rows, pfi_rows
from iml_feature_importance.pimp import pimp_null, pimp_pvalues
from iml_feature_importance.shap_fi import shap_abs_rows
from iml_feature_importance.stats import bonferroni_reject, kendall, mean_se, topk_overlap


def _extrapolation_data(n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Slides (PFI extrapolation, PIMP, CFI): x2 = x1 + small noise, y = x3 + noise, x4 irrelevant."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    X = pd.DataFrame({"x1": x1, "x2": x1 + rng.normal(0, 0.1, n), "x3": rng.normal(0, 1, n), "x4": rng.normal(0, 1, n)})
    return X, X["x3"] + pd.Series(rng.normal(0, np.sqrt(0.1), n))


def _named(X: pd.DataFrame, values: np.ndarray) -> dict[str, float]:
    return dict(zip(X.columns, values, strict=True))


class _SlideModel:
    """The fitted model of the slides, f(x) = 0.3 x1 - 0.3 x2 + x3 (it cancels on the data manifold)."""

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return 0.3 * X["x1"].to_numpy() - 0.3 * X["x2"].to_numpy() + X["x3"].to_numpy()


@pytest.fixture(scope="module")
def extrapolation():
    X_train, _ = _extrapolation_data(2000, seed=1)
    X_test, y_test = _extrapolation_data(1000, seed=2)
    return X_train, X_test, y_test


def test_pfi_extrapolates_on_dependent_features(extrapolation):
    _, X, y = extrapolation
    mean, se = mean_se(pfi_rows(_SlideModel(), X, y, n_repeats=5, seed=0))
    pfi = _named(X, mean)
    assert pfi["x1"] > 3 * se[0] and pfi["x2"] > 3 * se[1]  # PFI calls x1 and x2 relevant
    assert pfi["x3"] > 10 * pfi["x1"]
    assert abs(pfi["x4"]) < 1e-12  # unused by the model


def test_cfi_removes_extrapolation(extrapolation):
    X_train, X, y = extrapolation
    sampler = ConditionalSampler(X_train)
    cfi = _named(X, cfi_rows(_SlideModel(), X, y, sampler, n_repeats=5, seed=0).mean(axis=0))
    pfi = _named(X, pfi_rows(_SlideModel(), X, y, n_repeats=5, seed=0).mean(axis=0))
    assert cfi["x1"] < 0.1 * pfi["x1"] and cfi["x2"] < 0.1 * pfi["x2"]  # x1 can be reconstructed from x2
    assert cfi["x3"] > 1.0


def test_pimp_flags_only_x3():
    X, y = _extrapolation_data(1000, seed=3)
    X_tr, X_te, y_tr, y_te = X.iloc[:700], X.iloc[700:], y.iloc[:700], y.iloc[700:]
    model = LinearRegression().fit(X_tr, y_tr)
    observed = pfi_rows(model, X_te, y_te, n_repeats=5, seed=0).mean(axis=0)
    null = pimp_null(LinearRegression(), X_tr, y_tr, X_te, y_te, n_perm=100, seed=0)
    p = _named(X, pimp_pvalues(observed, null))
    assert p["x3"] < 1e-6
    assert p["x1"] > 0.05 and p["x2"] > 0.05 and p["x4"] > 0.05


def test_loco_misses_relied_on_correlated_features():
    """Slides (LOCO): x2 = x1 + noise, y = x2 + x3 + noise. LOCO of x1 and x2 is about 0, of x3 large."""
    rng = np.random.default_rng(4)
    n = 1000
    x1 = rng.normal(0, np.sqrt(5), n)
    X = pd.DataFrame({"x1": x1, "x2": x1 + rng.normal(0, np.sqrt(0.1), n), "x3": rng.normal(0, np.sqrt(5), n)})
    y = X["x2"] + X["x3"] + pd.Series(rng.normal(0, np.sqrt(2), n))
    X_tr, X_te, y_tr, y_te = X.iloc[:700], X.iloc[700:], y.iloc[:700], y.iloc[700:]
    full = LinearRegression().fit(X_tr, y_tr)
    loco = _named(X, loco_rows(LinearRegression(), X_tr, y_tr, X_te, y_te, full).mean(axis=0))
    assert loco["x3"] > 3.0
    assert abs(loco["x1"]) < 0.05 * loco["x3"] and abs(loco["x2"]) < 0.05 * loco["x3"]


def test_shap_unused_feature_gets_zero_and_local_accuracy():
    rng = np.random.default_rng(5)
    X = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500)})
    y = (X["a"] > 0).astype(float) * 2.0
    tree = DecisionTreeRegressor(max_depth=1).fit(X, y)
    phi = shap_abs_rows(tree, X.iloc[:100], X.iloc[100:200])
    assert np.all(phi[:, 1] == 0.0)  # missingness / dummy: b is never used
    # local accuracy: |phi_a| equals |f(x) - E f| for a model of one feature
    expected = np.abs(tree.predict(X.iloc[100:200]) - tree.predict(X.iloc[:100]).mean())
    assert np.allclose(phi[:, 0], expected)


def test_stats_helpers():
    assert kendall(np.array([1, 2, 3]), np.array([10, 20, 30])) == pytest.approx(1.0)
    assert topk_overlap(np.array([3, 2, 1, 0]), np.array([3, 0, 2, 1]), k=2) == 0.5
    assert bonferroni_reject(np.array([0.001, 0.02, 0.5, 0.9, 0.04])).tolist() == [True, False, False, False, False]
    mean, se = mean_se(np.array([[1.0], [3.0]]))
    assert mean[0] == 2.0 and se[0] == pytest.approx(1.0)
