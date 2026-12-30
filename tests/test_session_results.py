"""Check that comparison rows stay within the saved held-out split."""

import numpy as np
import pytest

from backend.app.sessions import session_results


def test_subject_comparison_rejects_a_subject_outside_the_held_out_set():
    models = {"logistic_regression": {"held_out_per_subject": [
        {"subject_id": 7, "epochs": 2, "class_counts": [1, 1], "accuracy": 0.5},
    ]}}
    with pytest.raises(ValueError, match="do not cover the saved held-out subjects"):
        session_results(models, {5: np.array([0, 1])}, np.array([0, 1]))


def test_subject_comparison_rejects_wrong_class_counts():
    models = {"logistic_regression": {"held_out_per_subject": [
        {"subject_id": 5, "epochs": 2, "class_counts": [0, 2], "accuracy": 0.5},
    ]}}
    with pytest.raises(ValueError, match="do not match held-out subject 5"):
        session_results(models, {5: np.array([0, 1])}, np.array([0, 1]))
