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

from iml_feature_importance.stats import corrected_se  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DATASETS = ["abalone", "cpu_activity", "miami_housing"]
T1, T2 = 0.3 / 0.7, 0.2 / 0.6  # n_test / n_train of the Task 1 and Task 2 splits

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


def _mean_se(df: pd.DataFrame, col: str, test_train: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean over splits and the overlap-corrected standard error (Nadeau and Bengio 2003)."""
    g = df.groupby("dataset")[col].agg(["mean", ("cse", lambda v: corrected_se(v, test_train))]).reindex(DATASETS)
    return g["mean"].to_numpy(), g["cse"].fillna(0).to_numpy()


def _noise_shares(imp: pd.DataFrame) -> pd.DataFrame:
    """Per run: share of total importance (negatives clipped to 0) that falls on the 10 noise columns."""
    rows = []
    for (name, split), df in imp.groupby(["dataset", "split"]):
        row = {"dataset": name, "split": split}
        for (model, data, method), g in df.groupby(["model", "data", "method"]):
            v = g.set_index("feature").importance.clip(lower=0)
            row[f"{model}_{data}_{method}"] = v[v.index.str.startswith("noise_")].sum() / v.sum()
        rows.append(row)
    return pd.DataFrame(rows)


def _bar_figure(series: dict, ylabel: str, title: str, path: Path, ref: float | None = None) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    _grouped(ax, DATASETS, series, ylabel)
    if ref is not None:
        ax.axhline(ref, color=INK2, lw=1, ls="--")
        ax.text(2.45, ref, f"criterion {ref:g}", color=INK2, va="bottom", ha="right", fontsize=8)
    rows = (len(series) + 1) // 2
    ax.set_title(title, loc="left", fontsize=10, pad=8 + 15 * rows)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9, borderaxespad=0.3)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_task1(runs: pd.DataFrame, imp: pd.DataFrame, out: Path) -> None:
    """One figure per Task 1 case (C1, C3, C4, C5); C2 is :func:`fig_pimp`."""
    sh = _noise_shares(imp)
    ms = lambda df, c: _mean_se(df, c, T1)  # noqa: E731
    _bar_figure(
        {"PFI on the 300 training rows": ms(sh, "overfit_train_PFI"), "PFI on test data": ms(sh, "overfit_test_PFI")},
        "share of PFI on 10 noise columns",
        "C1: the overfit model's noise columns look important on training data only",
        out / "fig_c1_pfi.png",
    )
    _bar_figure(
        {"SHAP on test data": ms(sh, "overfit_test_SHAP"), "PFI on test data": ms(sh, "overfit_test_PFI")},
        "share of importance on 10 noise columns",
        "C5: SHAP credits noise the overfit model uses; loss-based PFI does not",
        out / "fig_c5_shap.png",
        ref=0.10,
    )
    _bar_figure(
        {"CFI / PFI, top feature": ms(runs, "c3_ratio_top"), "CFI / PFI, duplicate": ms(runs, "c3_ratio_dup")},
        "CFI relative to PFI",
        "C3: CFI of the top feature and its near-duplicate, relative to PFI",
        out / "fig_c3_cfi.png",
        ref=0.10,
    )
    loco = {
        "LOCO / PFI, top (1 seed)": ms(runs, "c4_ratio_top"),
        "LOCO / PFI, duplicate (1 seed)": ms(runs, "c4_ratio_dup"),
    }
    if "c4b_ratio_top" in runs:
        loco["LOCO / PFI, top (3 seeds)"] = ms(runs, "c4b_ratio_top")
        loco["LOCO / PFI, duplicate (3 seeds)"] = ms(runs, "c4b_ratio_dup")
    _bar_figure(
        loco,
        "LOCO relative to PFI",
        "C4: LOCO of the top feature and its near-duplicate, relative to PFI",
        out / "fig_c4_loco.png",
        ref=0.10,
    )


def fig_pimp(pimp: pd.DataFrame, out: Path) -> None:
    """C2: PIMP p-values of the noise columns (uniform if the test is calibrated)."""
    noise = pimp[pimp.feature.str.startswith("noise_")]
    m = pimp.groupby(["dataset", "split"]).size().iloc[0]
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.hist(noise.p, bins=np.linspace(0, 1, 21), color=SERIES[0], edgecolor="white", linewidth=2)
    for thr in (0.05, 0.05 / m):
        ax.axvline(thr, color=INK2, lw=1, ls="--")
    ax.text(0.62, ax.get_ylim()[1] * 0.9, f"dashed: 0.05 and Bonferroni 0.05/{m}", color=INK2, fontsize=8)
    ax.set_xlabel("PIMP p-value of a pure-noise column")
    ax.set_ylabel("count")
    ax.set_title(f"PIMP on {len(noise)} noise columns (15 runs x 10)", loc="left", fontsize=10)
    fig.savefig(out / "fig_c2_pimp.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_rashomon(agreement: pd.DataFrame, out: Path, stem: str, title: str) -> None:
    """Task 2: agreement across equally good models per method; markers show the noise floor."""
    methods = ["PFI", "SHAP", "CFI", "LOCO"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    series = {m: _mean_se(agreement[agreement.method == m], "tau", T2) for m in methods}
    _grouped(ax, DATASETS, series, "Kendall tau between equally good models")
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        self_tau, _ = _mean_se(agreement[agreement.method == m], "tau_self", T2)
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
        fig_task1(runs, pd.read_csv(r / "cases_importance.csv"), r)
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
