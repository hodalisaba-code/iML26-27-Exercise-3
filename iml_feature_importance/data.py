"""Dataset loading and splitting.

Three real regression datasets from the OpenML-CTR23 benchmark, chosen to span feature dependence and
signal strength (see README.md):

==================  =====  ==  ======================  ========================
dataset             n      p   feature dependence      signal (GBM R^2, 5-fold)
==================  =====  ==  ======================  ========================
abalone             4177   9   high (max abs r 0.99)   weak (0.54)
cpu_activity        8192   21  high (max abs r 0.94)   strong (0.98)
miami_housing       13932  15  low (max abs r 0.79)    strong (0.92)
==================  =====  ==  ======================  ========================

Datasets are downloaded from OpenML on the first call and cached in ``data/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

# OpenML downloads are cached here, relative to the current working directory.
DATA_HOME = Path("data")

OPENML_IDS = {"abalone": 44956, "cpu_activity": 44978, "miami_housing": 44983}
DATASETS = tuple(OPENML_IDS)


@dataclass(frozen=True)
class Dataset:
    """A preprocessed tabular regression dataset.

    :param name: Dataset name, used in result tables and plots.
    :param X: Numeric feature matrix without missing values.
    :param y: Target vector.
    """

    name: str
    X: pd.DataFrame
    y: pd.Series

    @property
    def feature_names(self) -> list[str]:
        return list(self.X.columns)


def load_dataset(name: str) -> Dataset:
    """Load one of :data:`DATASETS` from OpenML (cached in :data:`DATA_HOME`).

    Preprocessing:

    - abalone: the categorical ``sex`` (male / female / infant) is one-hot encoded, dropping the first level.
      The misspelled OpenML column ``cisvera_weight`` is renamed to ``viscera_weight``. Target: ``rings``.
    - cpu_activity: no preprocessing. Target: ``usr`` (percent of CPU time in user mode).
    - miami_housing: target is ``log(SALE_PRC)``, because sale prices are strongly right-skewed (skew 3.2).

    :param name: One of ``abalone``, ``cpu_activity``, ``miami_housing``.
    :return: The preprocessed dataset.
    :rtype: Dataset
    """
    if name not in OPENML_IDS:
        raise ValueError(f"unknown dataset {name!r}, choose from {DATASETS}")
    DATA_HOME.mkdir(exist_ok=True)
    bunch = fetch_openml(data_id=OPENML_IDS[name], as_frame=True, data_home=str(DATA_HOME), parser="auto")
    X = bunch.data.copy()
    y = bunch.target.astype(float)
    if name == "abalone":
        X = X.rename(columns={"cisvera_weight": "viscera_weight"})
        X = pd.get_dummies(X, columns=["sex"], drop_first=True, dtype=float)
    if name == "miami_housing":
        y = np.log(y).rename("log_SALE_PRC")
    return Dataset(name=name, X=X.astype(float).reset_index(drop=True), y=y.reset_index(drop=True))


def split_indices(n: int, fractions: tuple[float, ...], seed: int) -> list[np.ndarray]:
    """Randomly split ``range(n)`` into consecutive parts with the given fractions.

    :param n: Number of rows.
    :param fractions: Fractions of the parts, summing to 1, e.g. ``(0.7, 0.3)``.
    :param seed: Seed of the random permutation.
    :return: One index array per part.
    :rtype: list[np.ndarray]
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    order = np.random.default_rng(seed).permutation(n)
    cuts = np.round(np.cumsum(fractions)[:-1] * n).astype(int)
    return np.split(order, cuts)
