"""Impurity and within-subject permutation importance for the fitted STEW forest."""

from collections.abc import Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score

from ml.features.epoch_features import BAND_NAMES, BANDS, FEATURE_LAYOUT, FEATURE_NAMES

REPORT_NAME = "random_forest_importance.json"
MODEL_NAME = "random_forest.joblib"


def feature_groups() -> dict[str, list[tuple[str, np.ndarray]]]:
    """Resolve the model's feature columns into features, channels and bands."""
    channels = np.array([channel for channel, _, _, _, _ in FEATURE_LAYOUT])
    bands = np.array([band for _, _, band, _, _ in FEATURE_LAYOUT])
    return {
        "features": [(name, np.array([index])) for index, name in enumerate(FEATURE_NAMES)],
        "channels": [(f"Ch {channel}", np.flatnonzero(channels == channel)) for channel in range(1, 15)],
        "bands": [
            (f"{band.capitalize()} ({low}–{high} Hz)", np.flatnonzero(bands == band))
            for band, (low, high) in zip(BAND_NAMES, BANDS, strict=True)
        ],
    }


def within_subject_permutations(
    subjects: np.ndarray, repeats: int, seed: int,
) -> list[np.ndarray]:
    """Generate paired row permutations that never exchange epochs between subjects."""
    rng = np.random.default_rng(seed)
    subject_rows = [np.flatnonzero(subjects == subject) for subject in np.unique(subjects)]
    orders = []
    for _ in range(repeats):
        order = np.arange(len(subjects))
        for rows in subject_rows:
            order[rows] = rng.permutation(rows)
        orders.append(order)
    return orders


def ranked_importance(
    model: RandomForestClassifier,
    features: np.ndarray,
    labels: np.ndarray,
    groups: Sequence[tuple[str, np.ndarray]],
    orders: Sequence[np.ndarray],
    baseline_score: float,
) -> list[dict]:
    """Score repeated joint shuffles without permuting features outside each group."""
    perturbed = features.copy()
    impurity = model.feature_importances_
    results = []
    for name, columns in groups:
        decreases = []
        for order in orders:
            perturbed[:, columns] = features[np.ix_(order, columns)]
            predictions = model.predict(perturbed)
            decreases.append(baseline_score - balanced_accuracy_score(labels, predictions))
        perturbed[:, columns] = features[:, columns]
        results.append({
            "name": name,
            "feature_count": len(columns),
            "impurity": float(impurity[columns].sum()),
            "permutation_mean": float(np.mean(decreases)),
            "permutation_std": float(np.std(decreases, ddof=1)),
        })
    return sorted(results, key=lambda row: row["permutation_mean"], reverse=True)
