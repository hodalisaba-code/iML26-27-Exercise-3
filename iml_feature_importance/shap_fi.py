"""SHAP feature importance (Lundberg et al. 2018, Week 6 slides): I_j = mean over rows of |phi_j|.

Shapley values are computed with TreeSHAP in its interventional form: features outside a coalition take
values of background rows, the "randomly sampled observation" of the slides. TreeSHAP is exact for tree
ensembles, so the estimates carry no Monte Carlo noise. This matters here: a noisy estimate of phi_j for
a feature that the model does not use would still give mean |phi_j| > 0.

Unlike PFI, CFI and LOCO, SHAP importance is computed from predictions only, without the target or a loss.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator


def shap_abs_rows(model: BaseEstimator, X_background: pd.DataFrame, X_explain: pd.DataFrame) -> np.ndarray:
    """Absolute Shapley values per explained row.

    :param model: Fitted tree ensemble.
    :param X_background: Background rows that replace absent features.
    :param X_explain: Rows to explain.
    :return: ``|phi|`` of shape ``(n_explain, n_features)``; the column means are the SHAP importances.
    :rtype: np.ndarray
    """
    explainer = shap.TreeExplainer(model, data=X_background, feature_perturbation="interventional")
    phi = explainer.shap_values(X_explain, check_additivity=False)
    return np.abs(np.asarray(phi))
