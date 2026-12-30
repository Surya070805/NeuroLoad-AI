"""Tune STEW classical models on development subjects and compare on the saved test split."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from ml.datasets.stew_loader import FILE_HASHES, REVISION, load_stew
from ml.features.epoch_features import feature_matrix
from ml.training.classical import classical_models
from ml.training.tuning import GRIDS, development_folds, tune_classifier
from ml.training.validation import SEED, partition_rows
from scripts.train_baseline import held_out_scores, write_json


def write_comparison(path: Path, tuned: dict, baselines: dict) -> None:
    """Show paired fixed and tuned scores without treating search CV as a test score."""
    lines = [
        "# STEW subject-wise classical tuning", "",
        "The four searches used balanced accuracy on subject-grouped folds across the 38 development "
        "subjects. Each selected configuration was refitted on those 38 subjects. Held-out scores "
        "come from the original 10 held-out subjects.", "",
        "| Model | Selected parameters | Development CV balanced accuracy | Fixed held-out "
        "balanced accuracy | Tuned held-out balanced accuracy | Change (pp) | Tuned ROC AUC |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in tuned.items():
        search = result["development_cv"]
        params = ", ".join(
            f"`{key.split('__')[-1]}={value}`" for key, value in search["best_parameters"].items()
        )
        fixed = baselines[name]["held_out"]["balanced_accuracy"]
        test = result["held_out"]
        score = test["balanced_accuracy"]
        lines.append(
            f"| {name} | {params} | {search['mean']:.3f} | {fixed:.3f} | {score:.3f} | "
            f"{100 * (score - fixed):+.2f} | {test['roc_auc']:.3f} |"
        )
    lines.extend([
        "", "Development CV is the search criterion. The fixed baseline configuration was one "
        "of four candidates in each search. The majority-class reference has no tuned parameters.",
        "", "See [selection.json](selection.json) for all candidate scores and "
        "[development_cv.json](development_cv.json) for the subject IDs in each fold. "
        "[report.json](report.json) includes full held-out and per-subject results.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Freeze the selected models before accessing held-out features for scoring."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data/stew"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/reports"))
    args = parser.parse_args()

    started = perf_counter()
    baseline = json.loads((args.baseline_run / "report.json").read_text(encoding="utf-8"))
    if baseline["dataset"]["revision"] != REVISION or baseline["dataset"]["file_sha256"] != FILE_HASHES:
        raise ValueError("Baseline report uses a different dataset export")
    missing = GRIDS.keys() - baseline["models"].keys()
    if missing:
        raise ValueError(f"Baseline report is missing fixed models: {', '.join(sorted(missing))}")
    split_bytes = (args.baseline_run / "split.json").read_bytes()
    split = json.loads(split_bytes)
    epochs = load_stew(args.data_dir)
    rows = partition_rows(epochs.labels, epochs.subjects, split)
    development = np.sort(np.concatenate((rows["train"], rows["validation"])))
    labels = epochs.labels[development]
    subjects = epochs.subjects[development]
    folds, fold_manifest = development_folds(labels, subjects)

    run_id = datetime.now(timezone.utc).strftime("stew-tuning-%Y%m%dT%H%M%S%fZ")
    output = args.output_dir / run_id
    output.mkdir(parents=True)
    (output / "split.json").write_bytes(split_bytes)
    write_json(output / "development_cv.json", {
        "seed": SEED, "development_subjects": np.unique(subjects).tolist(), "folds": fold_manifest,
    })
    print(f"Saved subject-grouped development folds to {output}", flush=True)

    features = feature_matrix(epochs.signal, development)
    models = classical_models(extended=True)
    models["rbf_svm"].set_params(svc__cache_size=512)
    selection = {}
    fitted = {}
    with threadpool_limits(limits=1):
        for name, grid in GRIDS.items():
            print(f"Searching {name} on development subjects", flush=True)
            fitted[name], selection[name] = tune_classifier(models[name], grid, features, labels, folds)
            print(f"{name}: {selection[name]['best_parameters']} "
                  f"(development CV {selection[name]['mean']:.4f})", flush=True)
    write_json(output / "selection.json", selection)
    for name, model in fitted.items():
        joblib.dump(model, output / f"{name}_tuned.joblib")
    print("Selections saved. Evaluating the frozen models on the held-out split.", flush=True)

    test = rows["test"]
    test_features = feature_matrix(epochs.signal, test)
    tuned = {}
    with threadpool_limits(limits=1):
        for name, model in fitted.items():
            scores = held_out_scores(model, test_features, epochs.labels[test], epochs.subjects[test])
            fixed = baseline["models"][name]["held_out"]["balanced_accuracy"]
            tuned[name] = {
                "development_cv": selection[name],
                "fixed_baseline": name,
                "validation": None,
                "held_out_balanced_accuracy_change": scores["held_out"]["balanced_accuracy"] - fixed,
                **scores,
            }
            print(f"{name}: held-out balanced accuracy {scores['held_out']['balanced_accuracy']:.4f}", flush=True)

    write_json(output / "report.json", {
        "dataset": baseline["dataset"],
        "partitions": baseline["partitions"],
        "baseline_run": args.baseline_run.name,
        "device": "cpu",
        "models": baseline["models"] | {f"{name}_tuned": result for name, result in tuned.items()},
        "total_seconds": perf_counter() - started,
    })
    write_comparison(output / "README.md", tuned, baseline["models"])
    print(f"Comparison report: {output / 'README.md'}", flush=True)


if __name__ == "__main__":
    main()
