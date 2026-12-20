"""Figures for the README and the presentation, from the CSV files in ``results/``.

Usage::

    uv run python scripts/make_figures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DATASETS = ["abalone", "cpu_activity", "miami_housing"]

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "text.color": INK,
    }
)


def _grouped(ax, groups: list[str], series: dict[str, tuple[np.ndarray, np.ndarray]], ylabel: str) -> None:
    """Grouped bars with SE error bars; one color per series in fixed order."""
    width = 0.8 / len(series)
    x = np.arange(len(groups))
    for i, (label, (mean, se)) in enumerate(series.items()):
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, mean, width * 0.9, yerr=se, color=SERIES[i], label=label, error_kw={"ecolor": INK2, "lw": 1})
    ax.set_xticks(x, groups)
    ax.set_ylabel(ylabel)
    ax.axhline(0, color=AXIS, lw=1)


def _mean_se(df: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    g = df.groupby("dataset")[col].agg(["mean", "sem"]).reindex(DATASETS)
    return g["mean"].to_numpy(), g["sem"].fillna(0).to_numpy()


def fig_noise(runs: pd.DataFrame, imp: pd.DataFrame, out: Path) -> None:
    """C1 + C5: share of total importance that the overfit model's noise columns receive."""
    shares = []
    for (name, split), df in imp[imp.model == "overfit"].groupby(["dataset", "split"]):
        row = {"dataset": name, "split": split}
        for data, method in (("train", "PFI"), ("test", "PFI"), ("test", "SHAP")):
            v = df[(df.data == data) & (df.method == method)].set_index("feature").importance.clip(lower=0)
            row[f"{method} on {data} data"] = v[v.index.str.startswith("noise_")].sum() / v.sum()
        shares.append(row)
    shares = pd.DataFrame(shares)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cols = ["PFI on train data", "PFI on test data", "SHAP on test data"]
    _grouped(ax, DATASETS, {c: _mean_se(shares, c) for c in cols}, "share of importance on 10 noise columns")
    ax.set_title("Overfit model: pure-noise columns look important on train data and to SHAP", loc="left", fontsize=10)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(out / "fig_c1_c5_noise.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_redundant(runs: pd.DataFrame, out: Path) -> None:
    """C3 + C4: CFI and LOCO relative to PFI for the top feature and its near-duplicate."""
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cols = {
        "CFI / PFI, top feature": "c3_ratio_top",
        "CFI / PFI, duplicate": "c3_ratio_dup",
        "LOCO / PFI, top feature": "c4_ratio_top",
        "LOCO / PFI, duplicate": "c4_ratio_dup",
    }
    _grouped(ax, DATASETS, {k: _mean_se(runs, v) for k, v in cols.items()}, "importance relative to PFI")
    ax.axhline(0.1, color=INK2, lw=1, ls="--")
    ax.text(2.45, 0.1, "criterion 0.1", color=INK2, va="bottom", ha="right", fontsize=8)
    ax.set_title("Tuned model relies on the top feature, yet CFI and LOCO call it unimportant", loc="left", fontsize=10)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(out / "fig_c3_c4_redundant.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_pimp(pimp: pd.DataFrame, out: Path) -> None:
    """C2: PIMP p-values of the noise columns (uniform if the test is calibrated)."""
    noise = pimp[pimp.feature.str.startswith("noise_")]
    m = pimp.groupby(["dataset", "split"]).size().iloc[0]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(noise.p, bins=np.linspace(0, 1, 21), color=SERIES[0], edgecolor="white", linewidth=2)
    for thr, label in ((0.05, "0.05"), (0.05 / m, f"Bonferroni 0.05/{m}")):
        ax.axvline(thr, color=INK2, lw=1, ls="--")
        ax.text(thr + 0.01, ax.get_ylim()[1] * 0.9, label, color=INK2, fontsize=8)
    ax.set_xlabel("PIMP p-value of a pure-noise column")
    ax.set_ylabel("count")
    ax.set_title(f"PIMP on {len(noise)} noise columns (15 runs x 10)", loc="left", fontsize=10)
    fig.savefig(out / "fig_c2_pimp.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_rashomon(agreement: pd.DataFrame, out: Path, stem: str, title: str) -> None:
    """Task 2: agreement across equally good models per method; markers show the noise floor."""
    methods = ["PFI", "SHAP", "CFI", "LOCO"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    series = {m: _mean_se(agreement[agreement.method == m], "tau") for m in methods}
    _grouped(ax, DATASETS, series, "Kendall tau between equally good models")
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        self_tau, _ = _mean_se(agreement[agreement.method == m], "tau_self")
        pos = np.arange(len(DATASETS)) - 0.4 + width * (i + 0.5)
        ax.scatter(
            pos,
            self_tau,
            marker="_",
            s=120,
            color=INK,
            lw=2,
            zorder=3,
            label="same model, re-evaluated" if i == 0 else None,
        )
    ax.set_ylim(min(0, ax.get_ylim()[0]), 1.05)
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(out / f"{stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    r = args.results
    if (r / "cases_runs.csv").exists():
        runs = pd.read_csv(r / "cases_runs.csv")
        fig_noise(runs, pd.read_csv(r / "cases_importance.csv"), r)
        fig_redundant(runs, r)
        fig_pimp(pd.read_csv(r / "cases_pimp.csv"), r)
    if (r / "rashomon_agreement.csv").exists():
        title = "Pre-registered: 18 mixed tree ensembles, equally good = within 1 SE"
        fig_rashomon(pd.read_csv(r / "rashomon_agreement.csv"), r, "fig_task2_agreement", title)
    if (r / "rashomon_boost_agreement.csv").exists():
        title = "Follow-up: near-best boosting variants, equally good = within 2 % MSE"
        fig_rashomon(pd.read_csv(r / "rashomon_boost_agreement.csv"), r, "fig_task2_boost_agreement", title)
    print(f"figures written to {r}")


if __name__ == "__main__":
    main()
