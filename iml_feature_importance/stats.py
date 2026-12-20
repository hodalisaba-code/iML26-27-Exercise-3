"""Summary statistics: means with standard errors, rank agreement, multiple-testing correction."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import kendalltau


def mean_se(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column means and their standard errors (rows treated as independent draws).

    :param rows: Array of shape ``(n_rows, n_columns)``.
    :return: ``(mean, se)``, each of shape ``(n_columns,)``.
    :rtype: tuple[np.ndarray, np.ndarray]
    """
    rows = np.asarray(rows, dtype=float)
    return rows.mean(axis=0), rows.std(axis=0, ddof=1) / np.sqrt(rows.shape[0])


def kendall(a: np.ndarray, b: np.ndarray) -> float:
    """Kendall's tau-b between two importance vectors (1: same ranking, -1: reversed)."""
    return float(kendalltau(a, b).statistic)


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    """Fraction of the top-``k`` features of ``a`` that are also in the top-``k`` of ``b``."""
    top_a = set(np.argsort(-np.asarray(a))[:k])
    top_b = set(np.argsort(-np.asarray(b))[:k])
    return len(top_a & top_b) / k


def mean_pairwise(vectors: list[np.ndarray], metric) -> float:
    """Mean of ``metric`` over all unordered pairs of ``vectors``."""
    return float(np.mean([metric(a, b) for a, b in combinations(vectors, 2)]))


def bonferroni_reject(pvalues: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Reject H0 where ``p < alpha / m``, with ``m`` the number of tests (controls the family-wise error rate)."""
    p = np.asarray(pvalues)
    return p < alpha / p.size
