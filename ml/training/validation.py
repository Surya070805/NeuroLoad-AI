"""Create and check subject-disjoint partitions and cross-validation folds."""

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

SEED = 42
PARTITIONS = ("train", "validation", "test")


def subject_split(labels: np.ndarray, subjects: np.ndarray) -> dict:
    """Reserve 10 test and 10 validation subjects, then split training into folds."""
    development, test = next(
        GroupShuffleSplit(n_splits=1, test_size=10, random_state=SEED).split(
            labels, groups=subjects
        )
    )
    fit_local, validation_local = next(
        GroupShuffleSplit(n_splits=1, test_size=10, random_state=SEED).split(
            labels[development], groups=subjects[development]
        )
    )
    train = development[fit_local]
    validation = development[validation_local]
    grouped_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    folds = grouped_cv.split(labels[train], labels[train], subjects[train])
    return {
        "seed": SEED,
        "train": np.unique(subjects[train]).tolist(),
        "validation": np.unique(subjects[validation]).tolist(),
        "test": np.unique(subjects[test]).tolist(),
        "cv": [
            {
                "train": np.unique(subjects[train[fit]]).tolist(),
                "validation": np.unique(subjects[train[score]]).tolist(),
            }
            for fit, score in folds
        ],
    }


def partition_rows(labels: np.ndarray, subjects: np.ndarray, split: dict) -> dict:
    """Validate a manifest against the dataset and resolve subject IDs to row indices."""
    def resolve(groups: dict, names: tuple, expected: set) -> dict:
        rows = {}
        seen = set()
        for name in names:
            ids = groups[name]
            if not ids or any(type(subject) is not int for subject in ids):
                raise ValueError(f"{name} must contain integer subject IDs")
            subject_set = set(ids)
            if len(ids) != len(subject_set) or subject_set & seen:
                raise ValueError(f"{name} has duplicated or overlapping subjects")
            if not subject_set <= expected:
                raise ValueError(f"{name} contains subjects outside its allowed partition")
            seen.update(subject_set)
            rows[name] = np.flatnonzero(np.isin(subjects, ids))
            if not np.array_equal(np.unique(labels[rows[name]]), [0, 1]):
                raise ValueError(f"{name} must contain both classes")
        if seen != expected:
            raise ValueError("Subject partitions do not cover the expected subjects")
        return rows

    rows = resolve(split, PARTITIONS, set(subjects.tolist()))
    training_subjects = set(split["train"])
    seen_validation = set()
    folds = []
    for fold in split["cv"]:
        indices = resolve(fold, ("train", "validation"), training_subjects)
        validation_subjects = set(fold["validation"])
        if seen_validation & validation_subjects:
            raise ValueError("Repeated subjects across cross-validation validation folds")
        seen_validation.update(validation_subjects)
        folds.append(indices)
    if seen_validation != training_subjects or len(folds) != 4:
        raise ValueError("Expected four CV folds covering every training subject")
    rows["cv"] = folds
    return rows
