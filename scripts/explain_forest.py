"""Compute Random Forest importance from a saved run's held-out STEW subjects."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from ml.datasets.stew_loader import FILE_HASHES, REVISION, load_stew
from ml.explainability.forest_importance import (
    MODEL_NAME,
    REPORT_NAME,
    feature_groups,
    ranked_importance,
    within_subject_permutations,
)
from ml.features.epoch_features import FEATURE_NAMES, epoch_features
from ml.training.validation import SEED, partition_rows
from scripts.train_baseline import write_json


def main() -> None:
    """Reproduce the baseline score, measure importance and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data/stew"))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("At least two repeats are required to estimate standard deviation")

    report = json.loads((args.run / "report.json").read_text(encoding="utf-8"))
    dataset = report["dataset"]
    if dataset["revision"] != REVISION or dataset["file_sha256"] != FILE_HASHES:
        raise ValueError("Random Forest report uses a different dataset export")
    split_bytes = (args.run / "split.json").read_bytes()
    split = json.loads(split_bytes)
    epochs = load_stew(args.data_dir)
    rows = partition_rows(epochs.labels, epochs.subjects, split)["test"]
    labels, subjects = epochs.labels[rows], epochs.subjects[rows]
    model_bytes = (args.run / MODEL_NAME).read_bytes()
    # Load only the named artifact from the user-selected local training run.
    model = joblib.load(BytesIO(model_bytes))
    if (
        not isinstance(model, RandomForestClassifier)
        or model.n_features_in_ != len(FEATURE_NAMES)
        or not np.array_equal(model.classes_, [0, 1])
    ):
        raise ValueError("Expected the fitted STEW Random Forest feature schema")

    features = np.empty((len(rows), len(FEATURE_NAMES)))
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        features[start:start + len(batch)] = epoch_features(epochs.signal[batch])
    orders = within_subject_permutations(subjects, args.repeats, SEED)
    results = {}
    with threadpool_limits(limits=1):
        score = balanced_accuracy_score(labels, model.predict(features))
        saved_score = report["models"]["random_forest"]["held_out"]["balanced_accuracy"]
        if not np.isclose(score, saved_score, rtol=0, atol=1e-12):
            raise ValueError("Checkpoint does not reproduce the saved held-out balanced accuracy")
        for name, groups in feature_groups().items():
            print(f"Scoring {len(groups)} {name} over {args.repeats} repeats", flush=True)
            results[name] = ranked_importance(model, features, labels, groups, orders, score)

    importance = {
        "dataset": dataset,
        "split_sha256": sha256(split_bytes).hexdigest(),
        "model_sha256": sha256(model_bytes).hexdigest(),
        "held_out_subjects": split["test"],
        "held_out_epochs": len(rows),
        "baseline_balanced_accuracy": score,
        "repeats": args.repeats,
        "seed": SEED,
        **results,
    }
    output = args.run / REPORT_NAME
    with TemporaryDirectory(dir=args.run) as directory:
        temporary = Path(directory) / REPORT_NAME
        write_json(temporary, importance)
        temporary.replace(output)
    print(f"Random Forest importance report: {output}", flush=True)


if __name__ == "__main__":
    main()
