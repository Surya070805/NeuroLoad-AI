"""Subject-level bootstrap confidence intervals and ROC/PR curve utilities."""

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


def subject_bootstrap_ci(
    per_subject_scores: list[float] | np.ndarray,
    *,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute a nonparametric percentile bootstrap CI over independent subjects.

    Resampling happens strictly at the subject level (never individual epochs or
    model probabilities) so within-subject autocorrelation cannot shrink intervals.
    """
    values = np.asarray(per_subject_scores, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("per_subject_scores must be a 1D array of finite numbers")
    n_subjects = len(values)
    if n_subjects < 2:
        raise ValueError("Subject-level bootstrap requires at least 2 independent subjects")
    if not (0.5 < confidence < 1.0):
        raise ValueError("confidence must lie strictly between 0.5 and 1.0")
    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100")

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_subjects, size=(n_resamples, n_subjects))
    means = values[indices].mean(axis=1)
    alpha = 1.0 - confidence
    low, high = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "n_subjects": int(n_subjects),
        "mean": round(float(values.mean()), 6),
        "std": round(float(values.std(ddof=1)), 6),
        "confidence": float(confidence),
        "n_resamples": int(n_resamples),
        "ci_low": round(float(low), 6),
        "ci_high": round(float(high), 6),
        "method": "subject_level_percentile_bootstrap",
    }


def _downsample_pair(x: np.ndarray, y: np.ndarray, max_points: int) -> tuple[list[float], list[float]]:
    if len(x) <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.unique(np.linspace(0, len(x) - 1, max_points, dtype=int))
    return [round(float(v), 5) for v in x[idx]], [round(float(v), 5) for v in y[idx]]


def roc_pr_curves(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    *,
    max_points: int = 100,
) -> dict[str, Any]:
    """Compute binary ROC and Precision-Recall curves plus summary AUCs."""
    labels = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(y_scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError("y_true and y_scores must be 1D arrays of equal length")
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("ROC/PR curves require binary labels containing both 0 and 1")
    if not np.isfinite(scores).all():
        raise ValueError("y_scores contains non-finite values")

    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    fpr_ds, tpr_ds = _downsample_pair(fpr, tpr, max_points)
    rec_ds, prec_ds = _downsample_pair(recall[::-1], precision[::-1], max_points)
    return {
        "roc_auc": round(float(roc_auc_score(labels, scores)), 6),
        "pr_auc": round(float(average_precision_score(labels, scores)), 6),
        "roc": {"fpr": fpr_ds, "tpr": tpr_ds},
        "pr": {"recall": rec_ds, "precision": prec_ds},
    }
