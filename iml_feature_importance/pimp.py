"""PIMP: testing whether PFI differs from 0 (Altmann et al. 2010, Week 5 slides).

Null distribution: permute the target, refit the same learner, compute PFI. Repeating this gives, for every
feature, PFI values under H0 ("x_j is not associated with y"). The observed PFI (unpermuted target) is
compared against a Gaussian fitted to the null values (one of the distributions listed on the slide). The
Gaussian fit is used instead of the empirical rank because with ``n_perm`` null draws the empirical p-value
cannot go below 1 / (n_perm + 1), which is above the Bonferroni threshold 0.05 / p for p > 5 features.

Train and test targets are permuted independently, and PFI under H0 is computed on the test data, the same
data the observed PFI is computed on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.base import BaseEstimator, clone

from .importance import pfi_rows


def _null_draw(estimator, X_train, y_train, X_test, y_test, n_repeats, seed) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y_tr = rng.permutation(np.asarray(y_train, dtype=float))
    y_te = rng.permutation(np.asarray(y_test, dtype=float))
    model = clone(estimator).fit(X_train, y_tr)
    return pfi_rows(model, X_test, y_te, n_repeats=n_repeats, seed=seed).mean(axis=0)


def pimp_null(
    estimator: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_perm: int,
    seed: int,
    n_repeats: int = 3,
    n_jobs: int = 1,
) -> np.ndarray:
    """PFI under H0 for every feature.

    :param estimator: Unfitted learner (the same configuration as the explained model).
    :param X_train: Training features.
    :param y_train: Training target (permuted per draw).
    :param X_test: Test features.
    :param y_test: Test target (permuted per draw).
    :param n_perm: Number of target permutations.
    :param seed: Base seed; draw ``m`` uses ``seed + m``.
    :param n_repeats: Feature permutations per PFI computation.
    :param n_jobs: Parallel jobs over the draws.
    :return: Null PFI values of shape ``(n_perm, n_features)``.
    :rtype: np.ndarray
    """
    draws = Parallel(n_jobs=n_jobs)(
        delayed(_null_draw)(estimator, X_train, y_train, X_test, y_test, n_repeats, seed + m) for m in range(n_perm)
    )
    return np.vstack(draws)


def pimp_pvalues(observed: np.ndarray, null: np.ndarray) -> np.ndarray:
    """One-sided p-values P(PFI >= observed | H0) from a Gaussian fitted to each feature's null values.

    :param observed: Observed PFI per feature, shape ``(n_features,)``.
    :param null: Null PFI values, shape ``(n_perm, n_features)``.
    :return: p-value per feature.
    :rtype: np.ndarray
    """
    mu = null.mean(axis=0)
    sd = np.maximum(null.std(axis=0, ddof=1), 1e-12)
    return norm.sf((np.asarray(observed) - mu) / sd)
