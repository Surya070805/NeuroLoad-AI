"""Regression tests for grouped evaluation and single-epoch inference parity."""

from copy import deepcopy

import numpy as np
import pytest

from ml.features.epoch_features import epoch_features
from ml.training.validation import partition_rows, subject_split


@pytest.fixture
def grouped_labels():
    """Provide both classes for each of 48 independent synthetic subjects."""
    return np.tile([0, 1], 48), np.repeat(np.arange(1, 49), 2)


def test_split_is_deterministic_and_subject_disjoint(grouped_labels):
    labels, subjects = grouped_labels
    split = subject_split(labels, subjects)
    assert split == subject_split(labels, subjects)
    rows = partition_rows(labels, subjects, split)
    assert [len(rows[name]) for name in ("train", "validation", "test")] == [56, 20, 20]
    held_out = set(split["test"])
    for fold in rows["cv"]:
        fit = set(subjects[fold["train"]])
        score = set(subjects[fold["validation"]])
        assert fit.isdisjoint(score)
        assert held_out.isdisjoint(fit | score)


def test_split_rejects_test_subject_in_training(grouped_labels):
    labels, subjects = grouped_labels
    split = deepcopy(subject_split(labels, subjects))
    split["train"].append(split["test"][0])
    with pytest.raises(ValueError, match="overlapping subjects"):
        partition_rows(labels, subjects, split)


def test_split_rejects_partition_without_both_classes(grouped_labels):
    labels, subjects = grouped_labels
    split = subject_split(labels, subjects)
    labels[np.isin(subjects, split["test"])] = 0
    with pytest.raises(ValueError, match="test must contain both classes"):
        partition_rows(labels, subjects, split)


def test_batch_and_independent_epoch_features_match():
    epochs = np.random.default_rng(15).normal(size=(3, 14, 256))
    batch = epoch_features(epochs)
    assert batch.shape == (3, 140)
    np.testing.assert_allclose(batch[1], epoch_features(epochs[1:2])[0])


def test_flat_and_nonfinite_epochs():
    epochs = np.zeros((1, 14, 256))
    np.testing.assert_array_equal(epoch_features(epochs), np.zeros((1, 140)))
    epochs[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        epoch_features(epochs)
