"""Loss-based feature importance: PFI, CFI and LOCO (Week 5 slides).

All three use the squared error and return a *per-row* matrix of loss differences with shape
``(n_rows, n_features)``. The importance is its column mean, and its standard error is the column
standard deviation over sqrt(n_rows) (see :func:`iml_feature_importance.stats.mean_se`).

- PFI (Breiman 2001): replace x_j by a permutation of itself (a sample from the marginal P(x_j)).
- CFI (Strobl et al. 2008): replace x_j by a sample from the conditional P(x_j | x_-j). The conditional is
  approximated by a regression model m_j(x_-j) plus permuted residuals:
  x~_j = m_j(x_-j) + perm(x_j - m_j(x_-j)). This keeps the dependence of x_j on x_-j, unlike PFI.
- LOCO (Lei et al. 2018): refit the learner without x_j and compare the losses. The slides define LOCO with
  the median of absolute errors; with the mean of squared errors it is R_emp(f_-j) - R_emp(f), the
  generalization noted on the same slide, and it is directly comparable to PFI and CFI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingRegressor


def squared_error(model: BaseEstimator, X: pd.DataFrame, y) -> np.ndarray:
    """Per-row squared error of a fitted model."""
    return (np.asarray(y, dtype=float) - model.predict(X)) ** 2


def pfi_rows(model: BaseEstimator, X: pd.DataFrame, y: pd.Series, n_repeats: int, seed: int) -> np.ndarray:
    """Permutation feature importance, per row.

    :param model: Fitted model.
    :param X: Evaluation features (train or test data).
    :param y: Evaluation target.
    :param n_repeats: Number of permutations per feature; the per-row loss differences are averaged over them.
    :param seed: Seed of the permutations.
    :return: Loss differences of shape ``(n_rows, n_features)``.
    :rtype: np.ndarray
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    base = squared_error(model, X, y)
    out = np.zeros((len(X), X.shape[1]))
    for j, col in enumerate(X.columns):
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            out[:, j] += squared_error(model, Xp, y) - base
    return out / n_repeats


class ConditionalSampler:
    """Sampler of x_j given x_-j: a regression model m_j per feature plus permuted residuals.

    The models m_j are fit once on training data and reused for every model that is explained on the same
    split (Task 2 explains many models on the same data).

    :param X_train: Features used to fit m_j (training data, so evaluation rows are not used for fitting).
    :param seed: Random seed of the regression models.
    """

    def __init__(self, X_train: pd.DataFrame, seed: int = 0):
        self.columns = list(X_train.columns)
        self.models = {}
        for col in self.columns:
            m = HistGradientBoostingRegressor(max_iter=200, random_state=seed)
            self.models[col] = m.fit(X_train.drop(columns=col), X_train[col])

    def sample(self, X: pd.DataFrame, col: str, rng: np.random.Generator) -> np.ndarray:
        """Draw x~_j for every row of ``X``: m_j(x_-j) plus a permutation of the residuals on ``X``."""
        fitted = self.models[col].predict(X.drop(columns=col))
        residuals = X[col].to_numpy() - fitted
        return fitted + rng.permutation(residuals)


def cfi_rows(
    model: BaseEstimator, X: pd.DataFrame, y: pd.Series, sampler: ConditionalSampler, n_repeats: int, seed: int
) -> np.ndarray:
    """Conditional feature importance, per row. Same as :func:`pfi_rows`, with conditional sampling.

    :param model: Fitted model.
    :param X: Evaluation features.
    :param y: Evaluation target.
    :param sampler: Conditional sampler fit on training data with the same columns as ``X``.
    :param n_repeats: Number of conditional draws per feature.
    :param seed: Seed of the draws.
    :return: Loss differences of shape ``(n_rows, n_features)``.
    :rtype: np.ndarray
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    base = squared_error(model, X, y)
    out = np.zeros((len(X), X.shape[1]))
    for j, col in enumerate(X.columns):
        for _ in range(n_repeats):
            Xc = X.copy()
            Xc[col] = sampler.sample(X, col, rng)
            out[:, j] += squared_error(model, Xc, y) - base
    return out / n_repeats


def loco_rows(
    estimator: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    full_model: BaseEstimator,
) -> np.ndarray:
    """Leave-one-covariate-out importance, per test row.

    :param estimator: Unfitted learner; a clone is refit once per left-out feature.
    :param X_train: Training features.
    :param y_train: Training target.
    :param X_test: Test features.
    :param y_test: Test target.
    :param full_model: The learner fit on all features (reference loss).
    :return: Loss differences of shape ``(n_test, n_features)``.
    :rtype: np.ndarray
    """
    y = np.asarray(y_test, dtype=float)
    base = squared_error(full_model, X_test, y)
    out = np.zeros((len(X_test), X_test.shape[1]))
    for j, col in enumerate(X_test.columns):
        reduced = clone(estimator).fit(X_train.drop(columns=col), y_train)
        out[:, j] = squared_error(reduced, X_test.drop(columns=col), y) - base
    return out
