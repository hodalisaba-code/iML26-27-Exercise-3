"""Task 1: try to fool PFI, PIMP, CFI, LOCO and SHAP importance on real data with reference columns.

For every dataset and split (70 % train / 30 % test), the real features are augmented with 10 independent
noise columns and a near-duplicate of the feature most correlated with y on the training data (see
``iml_feature_importance/references.py``). Two models are explained:

- ``tuned``: gradient boosting tuned by cross-validation on the full training data.
- ``overfit``: deep boosting trained on 300 training rows only, so it memorizes noise.

Output (``results/``): ``cases_importance.csv`` (one row per dataset, split, model, evaluation data, method,
feature, with mean and standard error over evaluation rows) and ``cases_pimp.csv`` (PIMP p-values).
The pass/fail criteria are applied by ``scripts/summarize_cases.py``.

Usage::

    uv run python scripts/run_cases.py --splits 5 --jobs 15
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from iml_feature_importance.data import DATASETS, load_dataset, split_indices
from iml_feature_importance.importance import ConditionalSampler, cfi_rows, loco_rows, pfi_rows
from iml_feature_importance.models import overfit_gbm, tuned_gbm
from iml_feature_importance.pimp import pimp_null, pimp_pvalues
from iml_feature_importance.references import add_references
from iml_feature_importance.shap_fi import shap_abs_rows
from iml_feature_importance.stats import mean_se

N_NOISE = 10
N_OVERFIT = 300
N_REPEATS = 5
N_PERM = 100
N_BACKGROUND = 100
N_SHAP = 500


def _records(rows: np.ndarray, columns, **keys) -> list[dict]:
    mean, se = mean_se(rows)
    return [{**keys, "feature": c, "importance": m, "se": s} for c, m, s in zip(columns, mean, se, strict=True)]


def top_feature(X: pd.DataFrame, y: pd.Series) -> str:
    """Real feature with the largest absolute correlation with y (on the data passed in)."""
    return X.corrwith(y).abs().idxmax()


def run_one(name: str, split: int) -> tuple[list[dict], list[dict]]:
    """All importance values of one dataset and split."""
    t0 = time.time()
    data = load_dataset(name)
    train, test = split_indices(len(data.y), (0.7, 0.3), seed=split)
    dup = top_feature(data.X.iloc[train], data.y.iloc[train])
    X = add_references(data.X, n_noise=N_NOISE, duplicate=dup, seed=split)
    X_tr, X_te, y_tr, y_te = X.iloc[train], X.iloc[test], data.y.iloc[train], data.y.iloc[test]
    cols = list(X.columns)
    rng = np.random.default_rng(split)
    background = X_tr.iloc[rng.choice(len(X_tr), N_BACKGROUND, replace=False)]
    sampler = ConditionalSampler(X_tr, seed=split)
    records: list[dict] = []

    # Tuned model: PFI, CFI, SHAP, LOCO on test data; PFI also on train data.
    est = tuned_gbm(X_tr, y_tr, seed=split)
    tuned = est.fit(X_tr, y_tr)
    keys = {"dataset": name, "split": split, "model": "tuned"}
    pfi_test = pfi_rows(tuned, X_te, y_te, N_REPEATS, seed=split)
    records += _records(pfi_test, cols, **keys, data="test", method="PFI")
    records += _records(pfi_rows(tuned, X_tr, y_tr, N_REPEATS, seed=split), cols, **keys, data="train", method="PFI")
    records += _records(
        cfi_rows(tuned, X_te, y_te, sampler, N_REPEATS, seed=split), cols, **keys, data="test", method="CFI"
    )
    records += _records(shap_abs_rows(tuned, background, X_te.iloc[:N_SHAP]), cols, **keys, data="test", method="SHAP")
    records += _records(loco_rows(est, X_tr, y_tr, X_te, y_te, tuned), cols, **keys, data="test", method="LOCO")

    # PIMP for the tuned model (null: permuted targets, same configuration refit).
    null = pimp_null(est, X_tr, y_tr, X_te, y_te, n_perm=N_PERM, seed=1000 * split)
    pvalues = pimp_pvalues(pfi_test.mean(axis=0), null)
    pimp = [
        {"dataset": name, "split": split, "feature": c, "pfi": o, "null_mean": m, "null_sd": s, "p": p}
        for c, o, m, s, p in zip(
            cols, pfi_test.mean(axis=0), null.mean(axis=0), null.std(axis=0, ddof=1), pvalues, strict=True
        )
    ]

    # Overfit model on a small sample: PFI and SHAP on its own training rows and on test data.
    small = rng.choice(len(X_tr), N_OVERFIT, replace=False)
    X_small, y_small = X_tr.iloc[small], y_tr.iloc[small]
    over = overfit_gbm(seed=split).fit(X_small, y_small)
    keys = {"dataset": name, "split": split, "model": "overfit"}
    for label, Xe, ye in (("train", X_small, y_small), ("test", X_te, y_te)):
        records += _records(pfi_rows(over, Xe, ye, N_REPEATS, seed=split), cols, **keys, data=label, method="PFI")
        records += _records(shap_abs_rows(over, background, Xe.iloc[:N_SHAP]), cols, **keys, data=label, method="SHAP")

    print(f"{name} split {split}: duplicate of {dup}, {time.time() - t0:.0f}s", flush=True)
    return records, pimp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=1, help="parallel (dataset, split) runs")
    parser.add_argument("--data", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    for name in args.data:  # download once before the parallel runs
        load_dataset(name)
    runs = Parallel(n_jobs=args.jobs)(delayed(run_one)(n, s) for n in args.data for s in range(args.splits))
    args.out.mkdir(exist_ok=True)
    pd.DataFrame([r for recs, _ in runs for r in recs]).to_csv(args.out / "cases_importance.csv", index=False)
    pd.DataFrame([r for _, pimp in runs for r in pimp]).to_csv(args.out / "cases_pimp.csv", index=False)
    print(f"wrote {args.out / 'cases_importance.csv'} and {args.out / 'cases_pimp.csv'}")


if __name__ == "__main__":
    main()
