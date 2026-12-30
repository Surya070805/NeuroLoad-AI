"""Fixed-configuration leave-one-subject-out validation on a development set."""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import LeaveOneGroupOut

LOSO_REPORT = "loso.json"
CHECKPOINT_FILE = "checkpoint.jsonl"
CHECKPOINT_META_FILE = "checkpoint_meta.json"


def subject_folds(subjects: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Hold out every subject once, retaining all other development subjects for fitting."""
    if len(np.unique(subjects)) < 2:
        raise ValueError("Leave-one-subject-out validation requires at least two subjects")
    return list(LeaveOneGroupOut().split(subjects, groups=subjects))


def fit_subject_fold(
    name: str, model, features: np.ndarray, labels: np.ndarray, subjects: np.ndarray,
    fit: np.ndarray, validation: np.ndarray,
) -> tuple[str, dict]:
    """Fit a fresh estimator and score the one excluded subject."""
    fitted = clone(model).fit(features[fit], labels[fit])
    actual = labels[validation]
    predicted = fitted.predict(features[validation])
    return name, {
        "subject_id": int(subjects[validation[0]]),
        "epochs": len(validation),
        "class_counts": np.bincount(actual, minlength=2).tolist(),
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
    }


def append_loso_checkpoint(handle, model_name: str, result: dict[str, Any]) -> None:
    """Append one completed (model, subject) fold record and flush to disk."""
    record = {"model": model_name, "result": result}
    handle.write(json.dumps(record) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def load_loso_checkpoint(
    directory: Path,
    expected_meta: dict[str, Any],
    model_names: list[str],
    valid_subjects: set[int],
) -> tuple[dict[str, dict[int, dict[str, Any]]], float]:
    """Validate checkpoint metadata and recover completed fold results.

    Ignores a truncated trailing line so recovery succeeds after an abrupt shutdown.
    """
    meta_path = directory / CHECKPOINT_META_FILE
    if not meta_path.is_file():
        raise ValueError(f"Resume directory is missing {CHECKPOINT_META_FILE}: {directory}")
    saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("dataset", "split_sha256", "development_subjects", "model_names"):
        if saved_meta.get(key) != expected_meta.get(key):
            raise ValueError(f"Checkpoint mismatch on '{key}'; cannot resume safely")

    recovered: dict[str, dict[int, dict[str, Any]]] = {name: {} for name in model_names}
    checkpoint_path = directory / CHECKPOINT_FILE
    if checkpoint_path.is_file():
        lines = checkpoint_path.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if index == len(lines) - 1:
                    break  # tolerate partial write at EOF after hard shutdown
                raise ValueError(f"Corrupt checkpoint line {index + 1} in {checkpoint_path}") from None
            model_name = record.get("model")
            result = record.get("result")
            if (
                model_name not in recovered
                or not isinstance(result, dict)
                or type(result.get("subject_id")) is not int
                or result["subject_id"] not in valid_subjects
            ):
                raise ValueError(f"Invalid checkpoint entry at line {index + 1}")
            recovered[model_name][result["subject_id"]] = result
    prior_seconds = float(saved_meta.get("elapsed_seconds", 0.0))
    return recovered, prior_seconds
