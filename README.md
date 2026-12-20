# iML 26/27 Exercise 3: Fooling Loss-Based Feature Importance

Two questions about the feature importance methods of the lecture (Week 5: PFI, PIMP, CFI, LOCO; Week 6: SHAP
feature importance):

- **Task 1 (fool the methods):** on real data, does each method's slide claim hold, and where does its converse
  fail? One case per method.
- **Task 2 (own question):** do *equally good* models tell the same importance story, and does that depend on
  the method and on feature dependence?

The criteria and the hypothesis below were fixed and committed **before** any experiment on real data was run
(see the git history).

## Installation

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned in `.python-version`.

```bash
uv sync --extra dev
uv run pytest            # calibration on the slide examples + offline smoke tests
uv run ruff check .
```

## Usage

```bash
uv run python scripts/run_cases.py --splits 5 --jobs 15      # Task 1
uv run python scripts/summarize_cases.py
uv run python scripts/run_rashomon.py --splits 5 --jobs 15   # Task 2
uv run python scripts/summarize_rashomon.py
```

Datasets are downloaded from OpenML on the first run and cached in `data/`. Results are written to `results/`.

## Repository structure

| Path | Content |
|---|---|
| `iml_feature_importance/data.py` | Dataset loading (OpenML) and random splits |
| `iml_feature_importance/references.py` | Reference columns with a known role (noise, near-duplicate) |
| `iml_feature_importance/models.py` | Tuned and overfit boosting, candidate pool for Task 2 |
| `iml_feature_importance/importance.py` | PFI, CFI (conditional sampler), LOCO |
| `iml_feature_importance/pimp.py` | PIMP null distribution and p-values |
| `iml_feature_importance/shap_fi.py` | SHAP importance (interventional TreeSHAP) |
| `iml_feature_importance/stats.py` | Standard errors, Kendall tau, top-k overlap, Bonferroni |
| `scripts/` | Experiment runners and the scripts that apply the pre-registered criteria |
| `tests/test_methods.py` | Each method reproduces its slide toy example |
| `tests/test_smoke.py` | Both pipelines run end to end on a small synthetic dataset |

## Datasets

Three real regression datasets from the OpenML-CTR23 benchmark, none of them used in Exercise 2. They were
chosen so that feature dependence and signal strength vary in a controlled way (signal: 5-fold CV R^2 of a
default gradient boosting model, measured before the study):

| Dataset | OpenML | n | p | Target | Max abs feature correlation | Signal (R^2) |
|---|---|---|---|---|---|---|
| [abalone](https://www.openml.org/d/44956) | 44956 | 4177 | 9 | shell rings (age) | 0.99 (length, diameter) | 0.54 (weak) |
| [cpu_activity](https://www.openml.org/d/44978) | 44978 | 8192 | 21 | % CPU time in user mode | 0.94 (fork, vflt) | 0.98 (strong) |
| [miami_housing](https://www.openml.org/d/44983) | 44983 | 13932 | 15 | log sale price | 0.79 | 0.92 (strong) |

|  | Strong signal | Weak signal |
|---|---|---|
| **High dependence** | cpu_activity | abalone |
| **Low dependence** | miami_housing | (not covered) |

Wine quality was considered and rejected: its target is a human taste score with 7 values (R^2 0.47), so weak
signal and low dependence would have been confounded in the control.

## Method notes

- **Loss:** squared error everywhere. Every importance is a mean over evaluation rows of a per-row quantity, so
  its standard error (SE) is the row standard deviation over sqrt(n).
- **CFI:** P(x_j | x_-j) is approximated by a gradient boosting regression m_j(x_-j), fit on training data, plus
  permuted residuals on the evaluation data.
- **LOCO:** mean squared error instead of the median absolute error of the slide definition (the
  generalization given on the same slide), so LOCO is on the same scale as PFI and CFI.
- **PIMP:** 100 target permutations, Gaussian null per feature (one of the slide options). An empirical p-value
  cannot go below 1/101, which is above the Bonferroni threshold for more than 5 features.
- **SHAP:** interventional TreeSHAP (exact for tree ensembles, so no Monte Carlo noise inflates mean |phi|),
  100 background rows, 500 explained rows.
- **Calibration:** `tests/test_methods.py` checks each implementation against the slide toy examples (PFI
  extrapolation, CFI on the same data, PIMP on the extrapolation example, the LOCO example, and SHAP
  missingness and local accuracy) before any real data is used.

## Task 1: fooling the methods (pre-registered)

**Idea.** Real data have no ground-truth importance, so reference columns with a role known by construction
are appended to the real features. The real features and the real target stay untouched (like feeding a known
reference signal into a measurement chain):

- 10 `noise_k` columns: independent standard normal, so no information about y (goal 2: no).
- `dup_<top>`: the real feature most correlated with y (on training data) plus 5 % noise, so it carries the
  same information as `<top>` (goal 2: yes) but no unique information (goal 3: no).

**Models.** `tuned`: gradient boosting, depth and number of trees chosen by 3-fold CV. `overfit`: depth 8,
500 rounds, learning rate 0.3, trained on only 300 training rows. 5 random 70/30 splits per dataset.

**Criteria.** "Significant" means more than 3 SE above 0. A claim counts as fooled on a dataset if its
criterion holds in at least 4 of 5 splits.

| Case | Slide claim tested | Model | Fooled if |
|---|---|---|---|
| C1 PFI, train vs test (the "test theory" question) | PFI_j > 0 means x_j is relevant for y | overfit | at least 5 of 10 noise columns have significant PFI on the training rows, and at most 1 on test data |
| C2 PIMP | a significant PIMP test means x_j is associated with y | tuned | pooled over 15 runs: at least 3 runs have a noise column with p < 0.05 without correction (Bonferroni is expected to remove them) |
| C3 CFI | CFI_j = 0 means x_j has no information about y | tuned | the model relies on `<top>` (significant PFI), yet CFI/PFI < 0.1 for both `<top>` and `dup_<top>` |
| C4 LOCO | LOCO_j = 0 means the model does not rely on x_j | tuned | the model relies on `<top>` (significant PFI), yet LOCO/PFI < 0.1 for both `<top>` and `dup_<top>` |
| C5 SHAP | high mean abs SHAP means x_j matters for performance | overfit | on test data the noise columns receive at least 10 % of the total SHAP importance, while at most 1 of them has significant PFI |

Secondary, reported without a criterion: for C2, the per-test false positive rate on the noise columns (the
nominal rate is 5 %); for C4, the number of noise columns with LOCO significantly different from 0 (refit noise).

## Task 2: do equally good models agree? (pre-registered)

**Question.** Many models fit a dataset almost equally well. If the importance ranking changes from one of them
to the next, the ranking describes the chosen model more than the data. Which methods give a stable ranking,
and does that depend on feature dependence?

**Design.** 5 random 60/20/20 splits per dataset, real features only. 18 tree-ensemble candidates (gradient
boosting, random forest, extremely randomized trees; 6 settings each). The equally good set contains every
model whose validation MSE is within one SE of the best (at least 3 models; if fewer qualify, the 3 best are
used and the run is flagged). For each method, agreement is the mean pairwise Kendall tau between the importance
vectors of the models in the set (secondary: top-3 overlap). The noise floor is the tau between two independent
evaluations of the best model.

**Hypothesis.** When features are correlated, equally good models can split weight between correlated features
in different ways. Marginal or prediction-based methods (PFI, SHAP) report that split directly. Conditional and
refit methods (CFI, LOCO) do not depend on how the weight is split, because the other feature of the pair can
stand in for the removed one. Hence, with gap = mean(tau_CFI, tau_LOCO) - mean(tau_PFI, tau_SHAP) per split:

- **H1:** on cpu_activity (high dependence, strong signal), gap > 0 by at least 3 SE.
- **H2:** the gap is larger on cpu_activity than on miami_housing (low dependence, strong signal), by at least
  3 SE.
- abalone (high dependence, weak signal) is exploratory: reported, no pre-registered direction.

The hypothesis is tested regardless of the outcome; a refuted hypothesis is reported as refuted.

### Follow-up (specified after the pre-registered run, before running it)

The pre-registered run exposed a design flaw. On cpu_activity and miami_housing (large n, strong signal) the
one-SE band of the best model is narrow: in 6 of 10 runs fewer than 3 models qualified, and the fallback took the
3 best, which were all boosting models and 6 to 16 % worse than the best. These sets are neither equally good nor
diverse, so they cannot test the mechanism behind the hypothesis. The pre-registered result stands as reported;
this follow-up repairs the set and repeats the test:

- Pool: 18 near-best boosting models (depth 5, 500 trees, the best configuration of the first pool on both
  strong-signal datasets), varying feature subsampling (`max_features` 0.5, 0.75, 1.0), learning rate (0.05, 0.1)
  and seed (3). Feature subsampling directly changes how weight is split between correlated features.
- Equally good: validation MSE within 2 % of the best, at most the 8 best (LOCO cost), at least 3 (flagged).
- Same splits, methods, metrics, noise floor, and the same H1 / H2 with the same 3 SE rule. abalone is again
  exploratory.

Run with `uv run python scripts/run_rashomon.py --splits 5 --jobs 15 --pool boosting --tol 0.02`, summarize with
`uv run python scripts/summarize_rashomon.py --prefix rashomon_boost`.

## Results

To be added after the runs.

## AI statement

To be added.
