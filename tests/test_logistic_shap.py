"""Check exact SHAP values with a fitted pipeline and a nonzero raw reference."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.explainability.logistic_shap import LogisticShap
from ml.features.epoch_features import FEATURE_NAMES


def test_independent_shap_uses_scaled_development_means():
    pytest.importorskip("shap")
    train = np.random.default_rng(42).normal(loc=3.0, size=(60, len(FEATURE_NAMES)))
    labels = (train[:, 0] + train[:, 6] > 6).astype(int)
    pipeline = make_pipeline(StandardScaler(), LogisticRegression()).fit(train, labels)
    model = LogisticShap(pipeline, len(train))
    values, base, score = model.contributions(train[:3])
    np.testing.assert_allclose(
        values, pipeline[0].transform(train[:3]) * pipeline[1].coef_, atol=1e-12,
    )
    np.testing.assert_allclose(base, pipeline.decision_function(train.mean(axis=0, keepdims=True))[0])
    np.testing.assert_allclose(score, pipeline.decision_function(train[:3]))
    assert np.isclose(np.sum(values[0]), score[0] - base[0])
    assert FEATURE_NAMES[0] == "Ch 1 · Log power delta (1–4 Hz)"
    assert FEATURE_NAMES[5] == "Ch 1 · Relative power delta (1–4 Hz)"
    assert FEATURE_NAMES[10] == "Ch 2 · Log power delta (1–4 Hz)"
