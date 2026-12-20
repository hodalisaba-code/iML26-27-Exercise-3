"""Reference columns with a role known by construction.

Real data have no ground-truth importance. To check a method on real data anyway, known reference columns
are appended to the real features, while the real features and the real target stay untouched:

- ``noise_<k>``: independent standard normal columns. Independent of y and of every other feature, so they
  carry no information about y (interpretation goal 2: no) and no unique information (goal 3: no).
- ``dup_<feature>``: a near-duplicate of a real feature (the feature plus 5 % Gaussian noise). It carries
  the information of the original about y (goal 2: yes) but almost none that the original does not
  already carry (goal 3: no).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DUP_NOISE = 0.05


def add_references(X: pd.DataFrame, n_noise: int, duplicate: str | None, seed: int) -> pd.DataFrame:
    """Return a copy of ``X`` with ``n_noise`` noise columns and optionally one near-duplicate appended.

    :param X: Real feature matrix.
    :param n_noise: Number of independent standard normal columns ``noise_1, ..., noise_<n_noise>``.
    :param duplicate: Name of the real feature to duplicate as ``dup_<feature>``, or ``None``.
    :param seed: Seed of the reference columns.
    :return: The augmented feature matrix.
    :rtype: pd.DataFrame
    """
    rng = np.random.default_rng(seed)
    out = X.copy()
    if duplicate is not None:
        col = X[duplicate].to_numpy()
        out[f"dup_{duplicate}"] = col + rng.normal(0.0, DUP_NOISE * col.std(), size=len(col))
    for k in range(1, n_noise + 1):
        out[f"noise_{k}"] = rng.standard_normal(len(X))
    return out


def noise_columns(columns) -> list[str]:
    """Names of the noise reference columns in ``columns``."""
    return [c for c in columns if c.startswith("noise_")]
