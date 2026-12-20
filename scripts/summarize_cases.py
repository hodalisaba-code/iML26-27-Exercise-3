"""Apply the pre-registered Task 1 criteria (README.md, "Task 1") to the output of ``run_cases.py``.

Every criterion is evaluated per (dataset, split). A claim counts as fooled on a dataset if its criterion
holds in at least 4 of 5 splits (PIMP: pooled over all runs, see below). "Significant" means more than
3 standard errors above 0 (one-sided).

Usage::

    uv run python scripts/summarize_cases.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

Z = 3.0
RATIO = 0.1
SHAP_SHARE = 0.10


def _get(df: pd.DataFrame, model: str, data: str, method: str) -> pd.DataFrame:
    sel = df[(df.model == model) & (df.data == data) & (df.method == method)]
    return sel.set_index("feature")


def _noise(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[frame.index.str.startswith("noise_")]


def _n_sig(frame: pd.DataFrame) -> int:
    return int((frame.importance > Z * frame.se).sum())


def _share(values: pd.Series) -> float:
    clipped = values.clip(lower=0)
    return float(clipped[clipped.index.str.startswith("noise_")].sum() / clipped.sum())


def per_run(imp: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, split) with the quantities of criteria C1, C3, C4, C5."""
    rows = []
    for (name, split), df in imp.groupby(["dataset", "split"]):
        dup = next(f for f in df.feature.unique() if f.startswith("dup_"))
        top = dup.removeprefix("dup_")
        pfi = _get(df, "tuned", "test", "PFI")
        row = {"dataset": name, "split": split, "top_feature": top}
        # C1: overfit model, noise columns significant on train data but not on test data.
        row["c1_noise_sig_train"] = _n_sig(_noise(_get(df, "overfit", "train", "PFI")))
        row["c1_noise_sig_test"] = _n_sig(_noise(_get(df, "overfit", "test", "PFI")))
        row["c1_fooled"] = row["c1_noise_sig_train"] >= 5 and row["c1_noise_sig_test"] <= 1
        # C5: overfit model on test data, share of SHAP importance on noise vs share of PFI on noise.
        row["c5_shap_noise_share"] = _share(_get(df, "overfit", "test", "SHAP").importance)
        row["c5_pfi_noise_share"] = _share(_get(df, "overfit", "test", "PFI").importance)
        row["c5_fooled"] = row["c5_shap_noise_share"] >= SHAP_SHARE and row["c1_noise_sig_test"] <= 1
        row["tuned_shap_noise_share"] = _share(_get(df, "tuned", "test", "SHAP").importance)
        # C3 / C4: tuned model relies on the top feature (PFI significant), but CFI / LOCO is about 0.
        relies = pfi.loc[top, "importance"] > Z * pfi.loc[top, "se"]
        pairs = [("c3", "CFI"), ("c4", "LOCO")]
        if (df.method == "LOCO3").any():  # 3-seed LOCO (run_loco_seeds.py), added after the pre-registration
            pairs.append(("c4b", "LOCO3"))
        for key, method in pairs:
            other = _get(df, "tuned", "test", method)
            for feat, tag in ((top, "top"), (dup, "dup")):
                row[f"{key}_ratio_{tag}"] = other.loc[feat, "importance"] / pfi.loc[feat, "importance"]
            row[f"{key}_fooled"] = bool(relies and row[f"{key}_ratio_top"] < RATIO and row[f"{key}_ratio_dup"] < RATIO)
        # C4 secondary: refit noise, noise columns with LOCO significantly different from 0.
        for key, method in pairs[1:]:
            loco_noise = _noise(_get(df, "tuned", "test", method))
            row[f"{key}_noise_loco_nonzero"] = int((loco_noise.importance.abs() > Z * loco_noise.se).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def pimp_summary(pimp: pd.DataFrame) -> pd.DataFrame:
    """C2: false positives of PIMP on the noise columns, without and with Bonferroni correction."""
    rows = []
    for (name, split), df in pimp.groupby(["dataset", "split"]):
        noise = df[df.feature.str.startswith("noise_")]
        rows.append(
            {
                "dataset": name,
                "split": split,
                "n_tests": len(df),
                "noise_fp_uncorrected": int((noise.p < 0.05).sum()),
                "noise_fp_bonferroni": int((noise.p < 0.05 / len(df)).sum()),
                "real_sig_bonferroni": int((df[~df.feature.str.startswith("noise_")].p < 0.05 / len(df)).sum()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    imp = pd.read_csv(args.results / "cases_importance.csv")
    if (args.results / "cases_loco3.csv").exists():
        loco3 = pd.read_csv(args.results / "cases_loco3.csv").rename(columns={"loco": "importance"})
        imp = pd.concat([imp, loco3.assign(model="tuned", data="test", method="LOCO3").drop(columns="loco_slide")])
    runs = per_run(imp)
    runs.to_csv(args.results / "cases_runs.csv", index=False)
    fooled = runs.groupby("dataset")[[c for c in runs.columns if c.endswith("_fooled")]].sum()
    pd.set_option("display.width", 200)
    print("Splits (of", runs.split.nunique(), ") in which each claim is fooled:\n", fooled, "\n")
    print(runs.groupby("dataset").mean(numeric_only=True).drop(columns="split").round(3).T, "\n")

    pimp = pimp_summary(pd.read_csv(args.results / "cases_pimp.csv"))
    pimp.to_csv(args.results / "cases_pimp_summary.csv", index=False)
    n_noise_tests = len(pimp) * 10
    print(f"C2 PIMP over {len(pimp)} runs and {n_noise_tests} noise tests:")
    print(f"  per-test false positive rate (p < 0.05): {pimp.noise_fp_uncorrected.sum() / n_noise_tests:.3f}")
    print(f"  runs with >= 1 noise false positive, uncorrected: {int((pimp.noise_fp_uncorrected > 0).sum())}")
    print(f"  runs with >= 1 noise false positive, Bonferroni:  {int((pimp.noise_fp_bonferroni > 0).sum())}")
    print(f"  real features significant after Bonferroni, mean per run: {np.mean(pimp.real_sig_bonferroni):.1f}")


if __name__ == "__main__":
    main()
