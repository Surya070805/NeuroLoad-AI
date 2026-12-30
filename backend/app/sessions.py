"""Compare saved model accuracy across the original held-out subjects."""

import csv
import json
from io import StringIO
from hashlib import sha256
from pathlib import Path

import numpy as np

from ml.training.loso import LOSO_REPORT


def session_results(
    models: dict, subject_rows: dict[int, np.ndarray], labels: np.ndarray,
    *, cohort: str = "held-out", result_key: str = "held_out_per_subject",
) -> dict:
    """Cross-check per-subject report rows against the evaluated dataset."""
    subjects = {
        subject: {
            "subject_id": subject,
            "epochs": len(rows),
            "class_counts": np.bincount(labels[rows], minlength=2).tolist(),
            "accuracy": {},
        }
        for subject, rows in sorted(subject_rows.items())
    }
    for model, scores in models.items():
        entries = scores.get(result_key, [])
        by_subject = {entry["subject_id"]: entry for entry in entries}
        if len(entries) != len(subjects) or by_subject.keys() != subjects.keys():
            raise ValueError(f"Per-subject results for {model} do not cover the saved {cohort} subjects")
        for subject, result in subjects.items():
            entry = by_subject[subject]
            accuracy = entry["accuracy"]
            if (
                entry["epochs"] != result["epochs"]
                or entry["class_counts"] != result["class_counts"]
                or not 0 <= accuracy <= 1
            ):
                raise ValueError(f"Per-subject results for {model} do not match {cohort} subject {subject}")
            result["accuracy"][model] = accuracy
    return {"models": list(models), "subjects": list(subjects.values())}


def loso_comparison(
    directory: Path, dataset: dict, split_bytes: bytes, models: dict,
    labels: np.ndarray, groups: np.ndarray, development_rows: np.ndarray,
) -> dict:
    """Read the LOSO report only when its cohorts and held-out references match."""
    report = json.loads((directory / LOSO_REPORT).read_text(encoding="utf-8"))
    split = json.loads(split_bytes)
    development_subjects = np.unique(groups[development_rows]).tolist()
    if (
        report["dataset"] != dataset
        or report["split_sha256"] != sha256(split_bytes).hexdigest()
        or report["development_subjects"] != development_subjects
        or report["held_out_subjects"] != split["test"]
    ):
        raise ValueError("LOSO report does not match the displayed dataset and saved subject split")
    comparison_models = report["models"]
    development = session_results(
        comparison_models,
        {subject: development_rows[groups[development_rows] == subject] for subject in development_subjects},
        labels, cohort="development", result_key="development_per_subject",
    )
    means = []
    for name, result in comparison_models.items():
        reference = models.get(name, {}).get("held_out_per_subject")
        if reference != result["held_out_per_subject"]:
            raise ValueError(f"LOSO held-out results do not match the displayed model {name}")
        means.append({
            "model": name,
            "development": float(np.mean([row["accuracy"][name] for row in development["subjects"]])),
            "held_out": float(np.mean([row["accuracy"] for row in reference])),
        })
    return development | {"mean_accuracy": means}


def sessions_csv(report: dict) -> str:
    """Serialize one row per held-out subject and model with unrounded accuracy."""
    with StringIO(newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("subject_id", "model", "epochs", "class_0_epochs", "class_1_epochs", "accuracy"))
        for subject in report["subjects"]:
            for model in report["models"]:
                writer.writerow((
                    subject["subject_id"],
                    model,
                    subject["epochs"],
                    *subject["class_counts"],
                    subject["accuracy"][model],
                ))
        return output.getvalue()
