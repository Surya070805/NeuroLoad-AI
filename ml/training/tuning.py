"""Bounded classical model search on subject-grouped development folds."""

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold

from ml.features.epoch_features import FEATURE_NAMES
from ml.training.validation import SEED

# The first candidate for every model is the fixed baseline. Exact score ties
# keep the earliest candidate in the configured order.
GRIDS = {
    "logistic_regression": {"logisticregression__C": [1.0, 0.03, 0.1, 10.0]},
    "random_forest": [
        {"max_depth": [14, 8, 20], "min_samples_leaf": [3]},
        {"max_depth": [14], "min_samples_leaf": [8]},
    ],
    "rbf_svm": [
        {"svc__C": [1.0, 0.3, 3.0], "svc__gamma": ["scale"]},
        {"svc__C": [1.0], "svc__gamma": [0.5 / len(FEATURE_NAMES)]},
    ],
    "hist_gradient_boosting": [
        {"max_iter": [100, 60, 150], "max_leaf_nodes": [31]},
        {"max_iter": [100], "max_leaf_nodes": [15]},
    ],
}


def development_folds(
    labels: np.ndarray, subjects: np.ndarray,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict]]:
    """Split development rows by subject and record which identities each fold sees."""
    splitter = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    folds = list(splitter.split(labels, labels, groups=subjects))
    manifest = []
    seen = set()
    for fit, validation in folds:
        train_ids = np.unique(subjects[fit]).tolist()
        validation_ids = np.unique(subjects[validation]).tolist()
        if set(train_ids).intersection(validation_ids) or seen.intersection(validation_ids):
            raise ValueError("Development CV has overlapping subject groups")
        if any(not np.array_equal(np.unique(labels[rows]), [0, 1]) for rows in (fit, validation)):
            raise ValueError("Development folds must contain both classes")
        seen.update(validation_ids)
        manifest.append({"train": train_ids, "validation": validation_ids})
    if seen != set(subjects.tolist()):
        raise ValueError("Development CV must validate each development subject once")
    return folds, manifest


def tune_classifier(
    model, grid: dict | list[dict], features: np.ndarray, labels: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> tuple:
    """Return the development-only selection, candidate scores and refitted classifier."""
    search = GridSearchCV(
        model, grid, cv=folds, scoring="balanced_accuracy", refit=False, error_score="raise",
    ).fit(features, labels)
    results = search.cv_results_
    candidates = [
        {
            "parameters": parameters,
            "scores": [float(results[f"split{fold}_test_score"][index]) for fold in range(len(folds))],
            "mean": float(results["mean_test_score"][index]),
            "std": float(results["std_test_score"][index]),
        }
        for index, parameters in enumerate(results["params"])
    ]
    fitted = clone(model).set_params(**search.best_params_).fit(features, labels)
    return fitted, {
        "scoring": "balanced_accuracy",
        "best_index": int(search.best_index_),
        "best_parameters": search.best_params_,
        "mean": float(search.best_score_),
        "candidates": candidates,
    }
