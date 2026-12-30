"""Regression checks for development-only folds and model selection."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.training.tuning import development_folds, tune_classifier


def test_development_folds_exclude_held_out_subjects_and_validate_each_development_subject():
    subjects = np.repeat(np.arange(1, 13), 4)
    labels = np.tile([0, 0, 1, 1], 12)
    development = subjects < 11
    folds, manifest = development_folds(labels[development], subjects[development])
    assert len(folds) == 4
    assert sorted(subject for fold in manifest for subject in fold["validation"]) == list(range(1, 11))
    for fold in manifest:
        assert set(fold["train"]).isdisjoint(fold["validation"])
        assert set(fold["train"] + fold["validation"]) == set(range(1, 11))


def test_tuning_scores_grouped_candidates_then_refits_pipeline_on_development_rows():
    subjects = np.repeat(np.arange(1, 9), 4)
    labels = np.tile([0, 0, 1, 1], 8)
    features = (3 * labels + subjects / 10).reshape(-1, 1)
    folds, _ = development_folds(labels, subjects)
    model = make_pipeline(StandardScaler(), LogisticRegression())
    fitted, result = tune_classifier(
        model, {"logisticregression__C": [1.0, 0.5]}, features, labels, folds,
    )
    assert result["best_parameters"] == {"logisticregression__C": 1.0}
    assert result["best_index"] == 0
    assert all(candidate["scores"] == [1.0] * 4 for candidate in result["candidates"])
    np.testing.assert_allclose(fitted[0].mean_, features.mean(axis=0))
