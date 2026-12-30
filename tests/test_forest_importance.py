"""Verify feature grouping and model-dependent score drops."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from ml.explainability.forest_importance import (
    feature_groups,
    ranked_importance,
    within_subject_permutations,
)
from ml.features.epoch_features import FEATURE_NAMES


def test_every_grouping_covers_the_feature_layout_exactly():
    groups = feature_groups()
    for name, count, group_size in (("features", 140, 1), ("channels", 14, 10), ("bands", 5, 28)):
        assert len(groups[name]) == count
        assert all(len(columns) == group_size for _, columns in groups[name])
        columns = np.concatenate([columns for _, columns in groups[name]])
        np.testing.assert_array_equal(np.sort(columns), np.arange(len(FEATURE_NAMES)))
    np.testing.assert_array_equal(groups["bands"][0][1][:4], [0, 5, 10, 15])


def test_group_permutation_detects_redundant_predictors_within_subjects():
    labels = np.tile([0, 1], 60)
    subjects = np.repeat([5, 13, 20], 40)
    features = np.column_stack((labels, labels, np.ones(len(labels))))
    model = RandomForestClassifier(n_estimators=16, random_state=42).fit(features, labels)
    orders = within_subject_permutations(subjects, repeats=5, seed=42)
    for order in orders:
        np.testing.assert_array_equal(subjects[order], subjects)
        np.testing.assert_array_equal(np.sort(order), np.arange(len(subjects)))
    comparison = ranked_importance(
        model, features, labels, [("joint signal", np.array([0, 1])), ("constant", np.array([2]))],
        orders, baseline_score=1.0,
    )
    assert comparison[0]["name"] == "joint signal"
    assert comparison[0]["permutation_mean"] > 0.35
    assert comparison[0]["impurity"] == pytest.approx(1.0)
    assert comparison[1]["permutation_mean"] == 0
    np.testing.assert_array_equal(features[:, 0], labels)
