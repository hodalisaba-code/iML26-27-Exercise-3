"""Smoke tests: the experiment pipelines run end to end on a small synthetic dataset (no download)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iml_feature_importance.data import Dataset, split_indices
from iml_feature_importance.references import add_references, noise_columns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _toy(n: int = 400) -> Dataset:
    rng = np.random.default_rng(0)
    a = rng.normal(size=n)
    X = pd.DataFrame({"a": a, "b": a + rng.normal(0, 0.3, n), "c": rng.normal(size=n), "d": rng.normal(size=n)})
    return Dataset("toy", X, pd.Series(2 * X["a"] + X["c"] + rng.normal(0, 0.5, n), name="y"))


def test_split_indices_partition():
    parts = split_indices(103, (0.6, 0.2, 0.2), seed=0)
    assert sorted(np.concatenate(parts).tolist()) == list(range(103))
    assert [len(p) for p in parts] == [62, 20, 21]


def test_add_references():
    X = _toy().X
    out = add_references(X, n_noise=3, duplicate="a", seed=0)
    assert list(out.columns[: X.shape[1]]) == list(X.columns)
    assert noise_columns(out.columns) == ["noise_1", "noise_2", "noise_3"]
    assert np.corrcoef(out["a"], out["dup_a"])[0, 1] > 0.99
    assert X.shape[1] == 4  # input not modified


@pytest.fixture
def fast_cases(monkeypatch):
    import run_cases

    monkeypatch.setattr(run_cases, "load_dataset", lambda name: _toy())
    monkeypatch.setattr(run_cases, "N_PERM", 5)
    monkeypatch.setattr(run_cases, "N_REPEATS", 1)
    monkeypatch.setattr(run_cases, "N_OVERFIT", 100)
    monkeypatch.setattr(run_cases, "N_SHAP", 50)
    monkeypatch.setattr(run_cases, "N_BACKGROUND", 30)
    return run_cases


def test_cases_pipeline(fast_cases):
    import summarize_cases

    records, pimp = fast_cases.run_one("toy", split=0)
    imp = pd.DataFrame(records)
    assert set(imp.method) == {"PFI", "CFI", "LOCO", "SHAP"}
    assert np.isfinite(imp.importance).all()
    runs = summarize_cases.per_run(imp)
    assert runs.loc[0, "top_feature"] == "a"
    pimp_runs = summarize_cases.pimp_summary(pd.DataFrame(pimp))
    assert pimp_runs.loc[0, "n_tests"] == 4 + 1 + fast_cases.N_NOISE


def test_rashomon_pipeline(monkeypatch):
    import run_rashomon
    import summarize_rashomon

    monkeypatch.setattr(run_rashomon, "load_dataset", lambda name: _toy())
    monkeypatch.setattr(run_rashomon, "N_REPEATS", 1)
    monkeypatch.setattr(run_rashomon, "N_SHAP", 50)
    monkeypatch.setattr(run_rashomon, "N_BACKGROUND", 30)
    records, agreement, models = run_rashomon.run_one("toy", split=0)
    agree = pd.DataFrame(agreement)
    assert set(agree.method) == set(run_rashomon.METHODS)
    assert agree.tau.between(-1, 1).all() and agree.tau_self.between(-1, 1).all()
    assert pd.DataFrame(models).in_set.sum() == agree.n_models.iloc[0] >= run_rashomon.MIN_MODELS
    assert len(summarize_rashomon.gaps(agree)) == 1
