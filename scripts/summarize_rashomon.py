"""Test the pre-registered Task 2 hypothesis (README.md, "Task 2") on the output of ``run_rashomon.py``.

Per split, the gap is the mean Kendall tau of the conditional / refit methods minus that of the marginal /
prediction methods:

    gap = mean(tau_CFI, tau_LOCO) - mean(tau_PFI, tau_SHAP)

- H1 (dependence): on cpu_activity, gap > 0 by at least 3 standard errors (over splits).
- H2 (control): gap(cpu_activity) - gap(miami_housing) > 0 by at least 3 standard errors.
- abalone (weak signal) is exploratory: reported, no pre-registered direction.

Usage::

    uv run python scripts/summarize_rashomon.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

Z = 3.0


def gaps(agreement: pd.DataFrame) -> pd.DataFrame:
    """Gap per (dataset, split)."""
    wide = agreement.pivot_table(index=["dataset", "split"], columns="method", values="tau")
    return ((wide["CFI"] + wide["LOCO"]) / 2 - (wide["PFI"] + wide["SHAP"]) / 2).rename("gap").reset_index()


def _mse(values: pd.Series) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--prefix", default="rashomon", help="rashomon or rashomon_boost (follow-up)")
    args = parser.parse_args()
    agreement = pd.read_csv(args.results / f"{args.prefix}_agreement.csv")
    models = pd.read_csv(args.results / f"{args.prefix}_models.csv")
    pd.set_option("display.width", 200)

    sets = models[models.in_set].groupby(["dataset", "split"]).size().groupby("dataset").agg(["mean", "min", "max"])
    print("Equally good models per split:\n", sets, "\n")
    print(
        "Fallback runs (fewer than 3 equally good):", int(models.groupby(["dataset", "split"]).fallback.first().sum())
    )
    table = agreement.groupby(["dataset", "method"])[["tau", "top3", "tau_self"]].agg(["mean", "sem"]).round(3)
    print("\nAgreement across equally good models (mean, SE over splits):\n", table, "\n")

    g = gaps(agreement)
    g.to_csv(args.results / f"{args.prefix}_gaps.csv", index=False)
    stats = {name: _mse(df.gap) for name, df in g.groupby("dataset")}
    for name, (m, s) in stats.items():
        print(f"gap {name}: {m:+.3f} (SE {s:.3f}, z = {m / s if s > 0 else float('nan'):+.1f})")
    if "cpu_activity" in stats:
        m, s = stats["cpu_activity"]
        print(f"\nH1 gap(cpu_activity) > 0 by >= {Z} SE: {'supported' if m > Z * s else 'not supported'}")
    if "cpu_activity" in stats and "miami_housing" in stats:
        (m1, s1), (m2, s2) = stats["cpu_activity"], stats["miami_housing"]
        d, sd = m1 - m2, np.hypot(s1, s2)
        verdict = "supported" if d > Z * sd else "not supported"
        print(f"H2 gap(cpu) - gap(miami) = {d:+.3f} (SE {sd:.3f}) > 0 by >= {Z} SE: {verdict}")


if __name__ == "__main__":
    main()
