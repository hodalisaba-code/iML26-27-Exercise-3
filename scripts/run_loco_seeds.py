"""Task 1, case C4: LOCO averaged over 3 refit seeds, plus the slide definition for reference.

Added after the pre-registered run (README.md, "Task 1"). Single-seed LOCO compares two random refits, so part
of LOCO_j is refit noise. Here the tuned model of every Task 1 run (same data, references and configuration as
``run_cases.py``) is refit with 3 seeds, with and without each feature:

- ``loco``: mean over seeds of the per-row squared-error difference (the definition used in ``run_cases.py``),
  with its standard error over test rows.
- ``loco_slide``: the slide definition, the median over test rows of |y - f_-j(x)| - |y - f(x)|, averaged over
  the seeds.

Output: ``results/cases_loco3.csv``.

Usage::

    uv run python scripts/run_loco_seeds.py --splits 5 --jobs 15
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from run_cases import N_NOISE, top_feature
from sklearn.base import clone

from iml_feature_importance.data import DATASETS, load_dataset, split_indices
from iml_feature_importance.models import tuned_gbm
from iml_feature_importance.references import add_references
from iml_feature_importance.stats import mean_se

SEEDS = (0, 1, 2)


def run_one(name: str, split: int) -> list[dict]:
    """3-seed LOCO for the tuned model of one Task 1 run."""
    t0 = time.time()
    data = load_dataset(name)
    train, test = split_indices(len(data.y), (0.7, 0.3), seed=split)
    dup = top_feature(data.X.iloc[train], data.y.iloc[train])
    X = add_references(data.X, n_noise=N_NOISE, duplicate=dup, seed=split)
    X_tr, X_te, y_tr = X.iloc[train], X.iloc[test], data.y.iloc[train]
    y = data.y.iloc[test].to_numpy()
    est = tuned_gbm(X_tr, y_tr, seed=split)
    sq = np.zeros((len(X_te), X.shape[1]))
    slide = np.zeros(X.shape[1])
    for s in SEEDS:
        seeded = clone(est).set_params(random_state=100 * split + s)
        full = clone(seeded).fit(X_tr, y_tr)
        err_full = y - full.predict(X_te)
        for j, col in enumerate(X.columns):
            reduced = clone(seeded).fit(X_tr.drop(columns=col), y_tr)
            err = y - reduced.predict(X_te.drop(columns=col))
            sq[:, j] += (err**2 - err_full**2) / len(SEEDS)
            slide[j] += np.median(np.abs(err) - np.abs(err_full)) / len(SEEDS)
    mean, se = mean_se(sq)
    print(f"{name} split {split}: {time.time() - t0:.0f}s", flush=True)
    return [
        {"dataset": name, "split": split, "feature": c, "loco": m, "se": e, "loco_slide": sl}
        for c, m, e, sl in zip(X.columns, mean, se, slide, strict=True)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--data", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    runs = Parallel(n_jobs=args.jobs)(delayed(run_one)(n, s) for n in args.data for s in range(args.splits))
    pd.DataFrame([r for run in runs for r in run]).to_csv(args.out / "cases_loco3.csv", index=False)
    print(f"wrote {args.out / 'cases_loco3.csv'}")


if __name__ == "__main__":
    main()
