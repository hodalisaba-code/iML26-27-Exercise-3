"""Task 2: do equally good models tell the same importance story?

For every dataset and split (60 % train / 20 % validation / 20 % test, real features only):

1. Fit the 18 candidate tree ensembles of :func:`iml_feature_importance.models.candidate_models`.
2. Equally good set R: every model whose validation MSE is at most the best validation MSE plus one standard
   error of it (if fewer than 3 qualify, the 3 best are used and the run is flagged).
3. For every model in R compute PFI, CFI, LOCO and SHAP importance on the test data.
4. Agreement per method: mean pairwise Kendall tau and top-3 overlap of the importance vectors over R.
5. Noise floor per method: Kendall tau between two independent evaluations of the *same* (best) model
   (new permutation / conditional draws, new SHAP background sample, LOCO refit with a new seed).

Output (``results/``): ``rashomon_importance.csv``, ``rashomon_agreement.csv``, ``rashomon_models.csv``.

Follow-up (``--pool boosting``, added after the pre-registered run, see README.md): the pool is
:func:`iml_feature_importance.models.boosting_variants`, R contains the models within ``--tol`` (relative) of the
best validation MSE, at most 8 (the best ones), at least 3 (flagged). Output prefix ``rashomon_boost_``.

Usage::

    uv run python scripts/run_rashomon.py --splits 5 --jobs 15
    uv run python scripts/run_rashomon.py --splits 5 --jobs 15 --pool boosting --tol 0.02
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

from iml_feature_importance.data import DATASETS, load_dataset, split_indices
from iml_feature_importance.importance import ConditionalSampler, cfi_rows, loco_rows, pfi_rows, squared_error
from iml_feature_importance.models import boosting_variants, candidate_models
from iml_feature_importance.shap_fi import shap_abs_rows
from iml_feature_importance.stats import kendall, mean_pairwise, mean_se, topk_overlap

METHODS = ("PFI", "CFI", "LOCO", "SHAP")
N_REPEATS = 5
N_BACKGROUND = 100
N_SHAP = 500
MIN_MODELS = 3
MAX_MODELS = 8
POOLS = {"mixed": candidate_models, "boosting": boosting_variants}
TOP_K = 3


def importances(est, model, X_tr, y_tr, X_te, y_te, sampler, background, seed, loco=True) -> dict[str, np.ndarray]:
    """Mean importance per feature for every method (one fitted model); LOCO is skipped if ``loco`` is False."""
    out = {
        "PFI": pfi_rows(model, X_te, y_te, N_REPEATS, seed).mean(axis=0),
        "CFI": cfi_rows(model, X_te, y_te, sampler, N_REPEATS, seed).mean(axis=0),
        "SHAP": shap_abs_rows(model, background, X_te.iloc[:N_SHAP]).mean(axis=0),
    }
    if loco:
        out["LOCO"] = loco_rows(est, X_tr, y_tr, X_te, y_te, model).mean(axis=0)
    return out


def equally_good(val_losses: dict[str, np.ndarray], tol: float | None = None) -> tuple[list[str], bool]:
    """Names of the equally good models (best first), and a fallback flag.

    ``tol=None``: within one standard error of the best validation MSE (pre-registered rule). Otherwise within a
    relative tolerance ``tol`` of it, at most :data:`MAX_MODELS`. Fewer than :data:`MIN_MODELS`: the best ones.
    """
    means = {k: v.mean() for k, v in val_losses.items()}
    best = min(means, key=means.get)
    if tol is None:
        _, se = mean_se(val_losses[best][:, None])
        limit = means[best] + se[0]
    else:
        limit = means[best] * (1 + tol)
    chosen = sorted((k for k, m in means.items() if m <= limit), key=means.get)
    if tol is not None:
        chosen = chosen[:MAX_MODELS]
    if len(chosen) >= MIN_MODELS:
        return chosen, False
    return sorted(means, key=means.get)[:MIN_MODELS], True


def run_one(name: str, split: int, pool: str = "mixed", tol: float | None = None) -> tuple[list[dict], ...]:
    """All importance vectors, agreement values and model losses of one dataset and split."""
    t0 = time.time()
    data = load_dataset(name)
    train, val, test = split_indices(len(data.y), (0.6, 0.2, 0.2), seed=split)
    X, y = data.X, data.y
    X_tr, X_va, X_te = X.iloc[train], X.iloc[val], X.iloc[test]
    y_tr, y_va, y_te = y.iloc[train], y.iloc[val], y.iloc[test]
    cols = list(X.columns)

    candidates = POOLS[pool](seed=split)
    fitted = {k: clone(est).fit(X_tr, y_tr) for k, est in candidates.items()}
    val_losses = {k: squared_error(m, X_va, y_va) for k, m in fitted.items()}
    chosen, fallback = equally_good(val_losses, tol)
    models = [
        {"dataset": name, "split": split, "model": k, "val_mse": v.mean(), "in_set": k in chosen, "fallback": fallback}
        for k, v in val_losses.items()
    ]

    rng = np.random.default_rng(split)
    background = X_tr.iloc[rng.choice(len(X_tr), N_BACKGROUND, replace=False)]
    sampler = ConditionalSampler(X_tr, seed=split)
    vectors = {
        k: importances(candidates[k], fitted[k], X_tr, y_tr, X_te, y_te, sampler, background, split) for k in chosen
    }
    records = [
        {"dataset": name, "split": split, "model": k, "method": meth, "feature": c, "importance": v}
        for k, vec in vectors.items()
        for meth in METHODS
        for c, v in zip(cols, vec[meth], strict=True)
    ]

    # Noise floor: the best model evaluated a second time with fresh randomness.
    best = chosen[0]
    est2 = clone(candidates[best]).set_params(random_state=split + 100)
    model2 = clone(est2).fit(X_tr, y_tr)
    background2 = X_tr.iloc[np.random.default_rng(split + 100).choice(len(X_tr), N_BACKGROUND, replace=False)]
    again = importances(None, fitted[best], X_tr, y_tr, X_te, y_te, sampler, background2, split + 100, loco=False)
    again["LOCO"] = loco_rows(est2, X_tr, y_tr, X_te, y_te, model2).mean(axis=0)

    agreement = []
    for meth in METHODS:
        vecs = [vectors[k][meth] for k in chosen]
        agreement.append(
            {
                "dataset": name,
                "split": split,
                "method": meth,
                "n_models": len(chosen),
                "tau": mean_pairwise(vecs, kendall),
                f"top{TOP_K}": mean_pairwise(vecs, lambda a, b: topk_overlap(a, b, TOP_K)),
                "tau_self": kendall(vectors[best][meth], again[meth]),
            }
        )
    print(f"{name} split {split}: {len(chosen)} equally good models, {time.time() - t0:.0f}s", flush=True)
    return records, agreement, models


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=1, help="parallel (dataset, split) runs")
    parser.add_argument("--data", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--pool", choices=list(POOLS), default="mixed")
    parser.add_argument("--tol", type=float, default=None, help="relative tolerance; default: one-SE rule")
    args = parser.parse_args()
    for name in args.data:
        load_dataset(name)
    runs = Parallel(n_jobs=args.jobs)(
        delayed(run_one)(n, s, args.pool, args.tol) for n in args.data for s in range(args.splits)
    )
    args.out.mkdir(exist_ok=True)
    prefix = "rashomon" if args.pool == "mixed" else "rashomon_boost"
    for i, stem in enumerate(("importance", "agreement", "models")):
        pd.DataFrame([r for run in runs for r in run[i]]).to_csv(args.out / f"{prefix}_{stem}.csv", index=False)
    print(f"wrote {prefix}_*.csv to {args.out}")


if __name__ == "__main__":
    main()
