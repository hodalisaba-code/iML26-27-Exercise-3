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


def corrected_se(values, test_train_ratio: float) -> float:
    """Standard error of a mean over J random train/test splits of the same data, corrected for overlap.

    The splits share most of their data, so their results are correlated and the naive s / sqrt(J) is too small.
    The corrected resampled variance of Nadeau and Bengio (2003) is s^2 * (1/J + n_test/n_train).

    :param values: One value per split.
    :param test_train_ratio: n_test / n_train of the splits, e.g. 0.3 / 0.7.
    :return: Corrected standard error.
    :rtype: float
    """
    v = np.asarray(values, dtype=float)
    return float(np.sqrt(v.var(ddof=1) * (1 / v.size + test_train_ratio)))
