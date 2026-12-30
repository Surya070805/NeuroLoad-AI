"""Unit tests for subject-level bootstrap CIs and ROC/PR curves."""

import numpy as np
import pytest

from ml.evaluation.statistics import roc_pr_curves, subject_bootstrap_ci


def test_subject_bootstrap_ci_bounds_and_validation() -> None:
    scores = [0.70, 0.72, 0.75, 0.78, 0.80, 0.82, 0.85, 0.74, 0.77, 0.79]
    res = subject_bootstrap_ci(scores, confidence=0.95, n_resamples=1000, seed=42)
    assert res["n_subjects"] == 10
    assert res["ci_low"] <= res["mean"] <= res["ci_high"]
    assert res["method"] == "subject_level_percentile_bootstrap"
    # Deterministic with fixed seed.
    assert res == subject_bootstrap_ci(scores, confidence=0.95, n_resamples=1000, seed=42)

    with pytest.raises(ValueError, match="at least 2"):
        subject_bootstrap_ci([0.8])
    with pytest.raises(ValueError, match="confidence"):
        subject_bootstrap_ci([0.7, 0.8], confidence=0.3)


def test_roc_pr_curves_binary_and_guards() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_scores = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    curves = roc_pr_curves(y_true, y_scores)
    assert curves["roc_auc"] == pytest.approx(1.0)
    assert curves["pr_auc"] == pytest.approx(1.0)
    assert len(curves["roc"]["fpr"]) == len(curves["roc"]["tpr"])
    assert len(curves["pr"]["recall"]) == len(curves["pr"]["precision"])

    with pytest.raises(ValueError, match="both 0 and 1"):
        roc_pr_curves(np.zeros(4, dtype=int), np.linspace(0, 1, 4))
