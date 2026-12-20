"""Models.

- :func:`tuned_gbm`: gradient-boosted trees, depth and number of trees chosen by 3-fold cross-validation.
  The "well-fit" model of Task 1. :func:`tuned_gbm` returns the *unfitted* winner, so PIMP can refit
  exactly the same configuration on permuted targets.
- :func:`overfit_gbm`: deep trees, many rounds, large learning rate, no subsampling. Trained on a small
  sample it memorizes the training noise (the "overfitting on noise features" example of the slides).
- :func:`candidate_models`: the pool of tree ensembles from which Task 2 selects the equally good models.
  All are tree ensembles, so SHAP is computed with the same exact estimator (TreeSHAP) for every model.
"""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GridSearchCV


def tuned_gbm(X: pd.DataFrame, y: pd.Series, seed: int, n_jobs: int = 1) -> BaseEstimator:
    """Choose depth and number of trees of a gradient-boosted tree model by 3-fold cross-validation.

    :param X: Training features.
    :param y: Training target.
    :param seed: Random seed of the model.
    :param n_jobs: Parallel jobs of the grid search.
    :return: The unfitted model with the best configuration.
    :rtype: BaseEstimator
    """
    search = GridSearchCV(
        GradientBoostingRegressor(learning_rate=0.05, subsample=0.7, random_state=seed),
        {"max_depth": [2, 3, 5], "n_estimators": [100, 300, 600]},
        cv=3,
        scoring="neg_mean_squared_error",
        n_jobs=n_jobs,
    )
    search.fit(X, y)
    return clone(search.best_estimator_)


def overfit_gbm(seed: int) -> BaseEstimator:
    """Deep trees, 500 rounds, learning rate 0.3, no subsampling: drives the training error to about 0."""
    return GradientBoostingRegressor(n_estimators=500, max_depth=8, learning_rate=0.3, subsample=1.0, random_state=seed)


def candidate_models(seed: int) -> dict[str, BaseEstimator]:
    """Pool of 18 tree-ensemble configurations for Task 2, keyed by ``<learner>_<setting>_s<seed>``.

    Three learners that spread weight over correlated features in different ways: boosting (greedy, tends to
    pick one of a correlated pair), random forests and extremely randomized trees (both spread weight more
    evenly, the latter more so). Each learner has 6 settings.

    :param seed: Random seed of every model.
    :return: Mapping from name to unfitted model.
    :rtype: dict[str, BaseEstimator]
    """
    models: dict[str, BaseEstimator] = {}
    for depth in (2, 3, 5):
        for n_trees in (200, 500):
            models[f"gbm_d{depth}_n{n_trees}_s{seed}"] = GradientBoostingRegressor(
                max_depth=depth, n_estimators=n_trees, learning_rate=0.05, subsample=0.7, random_state=seed
            )
    for name, cls in (("rf", RandomForestRegressor), ("et", ExtraTreesRegressor)):
        for max_features in (0.33, 0.66, 1.0):
            for leaf in (5, 10):
                models[f"{name}_mf{max_features}_l{leaf}_s{seed}"] = cls(
                    n_estimators=100, max_features=max_features, min_samples_leaf=leaf, random_state=seed
                )
    return models
