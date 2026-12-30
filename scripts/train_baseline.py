"""Train and evaluate the CPU baseline using verified MONSTER STEW epochs."""

import argparse
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
from time import perf_counter

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

from ml.datasets.stew_loader import (
    FILE_HASHES,
    REVISION,
    SAMPLE_RATE,
    SOURCE,
    convert_subject_ids,
    load_stew,
)
from ml.features.epoch_features import BANDPASS, BANDS, feature_matrix
from ml.training.classical import classical_models
from ml.training.validation import PARTITIONS, partition_rows, subject_split


def metrics(labels: np.ndarray, predicted: np.ndarray, positive: np.ndarray) -> dict:
    """Score a partition previously checked for both classes."""
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro")),
        "roc_auc": float(roc_auc_score(labels, positive)),
        "average_precision_class_1": float(average_precision_score(labels, positive)),
        "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
    }


def class_one_scores(model, features: np.ndarray) -> np.ndarray:
    """Use the SVM margin for ranking or class 1 probabilities where available."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1]
    return model.decision_function(features)


def evaluate(model, features: np.ndarray, labels: np.ndarray, rows: dict,
             subjects: np.ndarray) -> tuple:
    """Evaluate fixed settings with grouped CV, validation, then held-out testing."""
    fold_scores = []
    for fold in rows["cv"]:
        train, validation = fold["train"], fold["validation"]
        fitted = clone(model).fit(features[train], labels[train])
        fold_scores.append(metrics(
            labels[validation],
            fitted.predict(features[validation]),
            class_one_scores(fitted, features[validation]),
        ))
    cv_summary = {
        name: {
            "mean": float(np.mean([score[name] for score in fold_scores])),
            "std": float(np.std([score[name] for score in fold_scores], ddof=1)),
        }
        for name in fold_scores[0]
        if name != "confusion_matrix"
    }

    train, validation, test = (rows[name] for name in PARTITIONS)
    fitted = clone(model).fit(features[train], labels[train])
    validation_metrics = metrics(
        labels[validation], fitted.predict(features[validation]),
        class_one_scores(fitted, features[validation]),
    )

    # The configurations and decision rules are fixed before evaluation.
    # Fit on all development subjects for the final held-out comparison.
    development = np.sort(np.concatenate((train, validation)))
    fitted = clone(model).fit(features[development], labels[development])
    return fitted, {
        "grouped_cv": {"folds": fold_scores, "summary": cv_summary},
        "validation": validation_metrics,
        **held_out_scores(fitted, features[test], labels[test], subjects[test]),
    }


def held_out_scores(model, features: np.ndarray, labels: np.ndarray, subjects: np.ndarray) -> dict:
    """Report pooled and per-subject metrics for a frozen classifier."""
    predicted = model.predict(features)
    positive = class_one_scores(model, features)
    per_subject = []
    for subject in np.unique(subjects):
        mask = subjects == subject
        actual = labels[mask]
        per_subject.append({
            "subject_id": int(subject),
            "epochs": int(mask.sum()),
            "class_counts": np.bincount(actual, minlength=2).tolist(),
            "accuracy": float(accuracy_score(actual, predicted[mask])),
        })
    return {
        "held_out": metrics(labels, predicted, positive),
        "held_out_per_subject": per_subject,
        "held_out_mean_subject_accuracy": float(np.mean(
            [item["accuracy"] for item in per_subject]
        )),
    }


def write_json(path: Path, data: dict) -> None:
    """Write a strict JSON artifact."""
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_summary(path: Path, report: dict) -> None:
    """Summarize the experiment alongside the full machine-readable report."""
    lines = [
        "# STEW CPU baseline",
        "",
        f"The model predicts numeric classes in the [MONSTER STEW export]({SOURCE}).",
        "The class-code mapping, channel order, signal units, and complete upstream "
        "preprocessing are unconfirmed. Results describe this dataset and split.",
        "",
        "| Partition | Subjects | Epochs | Class 0 | Class 1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, counts in report["partitions"].items():
        lines.append(
            f"| {name} | {counts['subjects']} | {counts['epochs']:,} | "
            f"{counts['class_counts'][0]:,} | {counts['class_counts'][1]:,} |"
        )
    lines.extend([
        "",
        "| Model | Grouped CV balanced accuracy (mean ± SD) | Validation balanced "
        "accuracy | Held-out balanced accuracy | Held-out macro F1 | Held-out ROC AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, scores in report["models"].items():
        cv = scores["grouped_cv"]["summary"]["balanced_accuracy"]
        val, test = scores["validation"], scores["held_out"]
        lines.append(
            f"| {name} | {cv['mean']:.3f} ± {cv['std']:.3f} | "
            f"{val['balanced_accuracy']:.3f} | {test['balanced_accuracy']:.3f} | "
            f"{test['macro_f1']:.3f} | {test['roc_auc']:.3f} |"
        )
    lines.extend([
        "",
        "Four grouped CV folds use training subjects only. The validation column uses "
        "a model fitted on the training partition. Held-out metrics use a refit on "
        "all development subjects. Models used fixed settings and no tuning.",
    ])
    if "rbf_svm" in report["models"]:
        lines.append("SVM ranking metrics use the decision margin for class 1.")
    lines.extend([
        "",
        "See [report.json](report.json) for per-subject metrics and confusion matrices "
        "and [split.json](split.json) for the saved subject partitions.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run the verified CPU experiment or prepare the subject vector."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/stew"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/reports"))
    parser.add_argument("--split", type=Path, help="Reuse a saved split.json")
    parser.add_argument("--extended", action="store_true",
                        help="Include Random Forest, RBF SVM and histogram gradient boosting")
    parser.add_argument("--prepare-subject-ids", action="store_true")
    args = parser.parse_args()
    if args.prepare_subject_ids:
        print(convert_subject_ids(args.data_dir))
        return

    started = perf_counter()
    epochs = load_stew(args.data_dir)
    labels, subjects = epochs.labels, epochs.subjects
    split_bytes = args.split.read_bytes() if args.split else None
    split = json.loads(split_bytes) if split_bytes is not None else subject_split(labels, subjects)
    rows = partition_rows(labels, subjects, split)
    run_id = datetime.now(timezone.utc).strftime("stew-baseline-%Y%m%dT%H%M%S%fZ")
    output = args.output_dir / run_id
    output.mkdir(parents=True)
    if split_bytes is None:
        write_json(output / "split.json", split)
    else:
        (output / "split.json").write_bytes(split_bytes)
    print(f"Saved subject split to {output / 'split.json'}", flush=True)

    feature_start = perf_counter()
    features = feature_matrix(epochs.signal, np.arange(len(labels)))
    feature_seconds = perf_counter() - feature_start

    models = classical_models(args.extended)
    model_scores = {}
    with threadpool_limits(limits=1):
        for name, model in models.items():
            model_start = perf_counter()
            print(f"Evaluating {name} on the saved folds", flush=True)
            fitted, scores = evaluate(model, features, labels, rows, subjects)
            model_path = output / f"{name}.joblib"
            joblib.dump(fitted, model_path)
            model_scores[name] = {
                **scores,
                "estimator_parameters": {
                    name: step.get_params(deep=False) for name, step in model.steps
                } if hasattr(model, "steps") else model.get_params(deep=False),
                "fit_and_evaluation_seconds": perf_counter() - model_start,
                "artifact_bytes": model_path.stat().st_size,
            }
            print(f"{name}: held-out balanced accuracy "
                  f"{scores['held_out']['balanced_accuracy']:.4f}", flush=True)

    report = {
        "dataset": {
            "source": SOURCE, "revision": REVISION, "license": "CC BY 4.0",
            "file_sha256": FILE_HASHES, "shape": list(epochs.signal.shape),
            "sampling_hz": SAMPLE_RATE, "class_names": {"0": "class 0", "1": "class 1"},
        },
        "partitions": {
            name: {
                "subjects": len(split[name]),
                "epochs": len(rows[name]),
                "class_counts": np.bincount(labels[rows[name]], minlength=2).tolist(),
            }
            for name in PARTITIONS
        },
        "features": {
            "extractor": "ml.features.epoch_features.epoch_features",
            "bandpass_hz": BANDPASS, "welch_bands_hz": BANDS,
            "causal_filter_resets_per_epoch": True,
        },
        "models": model_scores,
        "device": "cpu",
        "python": platform.python_version(),
        "packages": {
            name: version(name) for name in ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")
        },
        "feature_extraction_seconds": feature_seconds,
        "total_seconds": perf_counter() - started,
    }
    write_json(output / "report.json", report)
    write_summary(output / "README.md", report)
    print(f"Evaluation report: {output / 'README.md'}")


if __name__ == "__main__":
    main()
