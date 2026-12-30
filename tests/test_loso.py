"""Verify that LOSO never trains on the scored subject and resumes safely."""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from ml.training.loso import (
    CHECKPOINT_FILE,
    CHECKPOINT_META_FILE,
    append_loso_checkpoint,
    fit_subject_fold,
    load_loso_checkpoint,
    subject_folds,
)


def test_loso_fits_only_other_development_subjects():
    subjects = np.repeat([1, 3, 8], 4)
    labels = np.array([0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1])
    features = np.zeros((len(labels), 1))
    folds = subject_folds(subjects)
    assert len(folds) == 3
    for index, (fit, validation) in enumerate(folds):
        assert set(subjects[fit]).isdisjoint(subjects[validation])
        assert len(set(subjects[validation])) == 1
        if index == 0:
            _, score = fit_subject_fold(
                "dummy", DummyClassifier(strategy="most_frequent"),
                features, labels, subjects, fit, validation,
            )
            assert score["subject_id"] == 1
            assert score["accuracy"] == 0.25


def test_loso_checkpoint_roundtrip_and_torn_line_recovery(tmp_path: Path):
    meta = {
        "dataset": {"revision": "test"},
        "split_sha256": "abc123",
        "development_subjects": [1, 3, 8],
        "model_names": ["dummy", "logistic_regression"],
        "elapsed_seconds": 12.5,
    }
    (tmp_path / CHECKPOINT_META_FILE).write_text(json.dumps(meta), encoding="utf-8")
    ckpt_path = tmp_path / CHECKPOINT_FILE
    with ckpt_path.open("a", encoding="utf-8") as handle:
        append_loso_checkpoint(handle, "dummy", {"subject_id": 1, "accuracy": 0.5})
        append_loso_checkpoint(handle, "dummy", {"subject_id": 3, "accuracy": 0.75})
        # Simulate duplicate entry overwriting latest cleanly.
        append_loso_checkpoint(handle, "dummy", {"subject_id": 1, "accuracy": 0.6})
        # Simulate torn trailing write from abrupt power loss.
        handle.write('{"model": "logistic_regression", "result": {"subject_i')

    recovered, prior_seconds = load_loso_checkpoint(tmp_path, meta, meta["model_names"], {1, 3, 8})
    assert prior_seconds == 12.5
    assert set(recovered["dummy"].keys()) == {1, 3}
    assert recovered["dummy"][1]["accuracy"] == 0.6
    assert recovered["logistic_regression"] == {}

    # Reject mismatched split hash.
    bad_meta = {**meta, "split_sha256": "different"}
    with pytest.raises(ValueError, match="split_sha256"):
        load_loso_checkpoint(tmp_path, bad_meta, meta["model_names"], {1, 3, 8})
