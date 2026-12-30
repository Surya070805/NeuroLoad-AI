"""Compare development-subject LOSO scores against the saved held-out baselines.

Supports incremental JSONL checkpointing and safe resume via ``--resume <run_dir>``.
"""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

from joblib import Parallel, delayed
import numpy as np
from threadpoolctl import threadpool_limits

from ml.datasets.stew_loader import FILE_HASHES, REVISION, load_stew
from ml.features.epoch_features import feature_matrix
from ml.training.classical import classical_models
from ml.training.loso import (
    CHECKPOINT_FILE,
    CHECKPOINT_META_FILE,
    LOSO_REPORT,
    append_loso_checkpoint,
    fit_subject_fold,
    load_loso_checkpoint,
    subject_folds,
)
from ml.training.validation import partition_rows
from scripts.train_baseline import write_json


def main() -> None:
    """Fit one model per fixed configuration and development subject with checkpoint/resume."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data/stew"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/reports"))
    parser.add_argument("--resume", type=Path, default=None, help="Resume an interrupted stew-loso-* run directory")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("Jobs must be positive")

    baseline = json.loads((args.baseline_run / "report.json").read_text(encoding="utf-8"))
    if baseline["dataset"]["revision"] != REVISION or baseline["dataset"]["file_sha256"] != FILE_HASHES:
        raise ValueError("Baseline report uses a different dataset export")
    split_bytes = (args.baseline_run / "split.json").read_bytes()
    split = json.loads(split_bytes)
    split_hash = sha256(split_bytes).hexdigest()
    epochs = load_stew(args.data_dir)
    rows = partition_rows(epochs.labels, epochs.subjects, split)
    development = np.sort(np.concatenate((rows["train"], rows["validation"])))
    subjects, labels = epochs.subjects[development], epochs.labels[development]
    dev_subject_ids = np.unique(subjects).tolist()
    dev_subject_set = set(dev_subject_ids)
    folds = subject_folds(subjects)
    models = classical_models(extended=True)
    for name, model in models.items():
        settings = {key: step.get_params(deep=False) for key, step in model.steps} if hasattr(
            model, "steps"
        ) else model.get_params(deep=False)
        if baseline["models"][name]["estimator_parameters"] != settings:
            raise ValueError(f"Saved settings differ from the fixed configuration for {name}")

    # Control CPU and cache use for concurrent folds without changing the learned settings.
    models["random_forest"].set_params(n_jobs=1)
    models["rbf_svm"].set_params(svc__cache_size=384)

    expected_meta = {
        "dataset": baseline["dataset"],
        "split_sha256": split_hash,
        "development_subjects": dev_subject_ids,
        "model_names": list(models),
        "baseline_run": args.baseline_run.name,
    }

    started = perf_counter()
    if args.resume is not None:
        output = args.resume
        if not output.is_dir():
            raise FileNotFoundError(f"Resume directory does not exist: {output}")
        if (output / "split.json").read_bytes() != split_bytes:
            raise ValueError("Resume directory split.json does not match --baseline-run")
        results_by_subject, prior_seconds = load_loso_checkpoint(
            output, expected_meta, list(models), dev_subject_set
        )
        resumed_count = sum(len(entries) for entries in results_by_subject.values())
        print(
            f"Resuming LOSO from {output} ({resumed_count}/{len(models) * len(folds)} folds already completed, "
            f"{prior_seconds:.1f}s prior elapsed).",
            flush=True,
        )
    else:
        run_id = datetime.now(timezone.utc).strftime("stew-loso-%Y%m%dT%H%M%S%fZ")
        output = args.output_dir / run_id
        output.mkdir(parents=True)
        (output / "split.json").write_bytes(split_bytes)
        write_json(output / CHECKPOINT_META_FILE, {**expected_meta, "elapsed_seconds": 0.0})
        results_by_subject = {name: {} for name in models}
        prior_seconds = 0.0
        print(
            f"Development LOSO: {len(folds)} subjects, {len(models)} fixed models, jobs={args.jobs}. "
            f"Run: {output}",
            flush=True,
        )

    pending = [
        (name, model, fit, validation)
        for name, model in models.items()
        for fit, validation in folds
        if int(subjects[validation[0]]) not in results_by_subject[name]
    ]

    if pending:
        print(f"Dispatching {len(pending)} pending folds (checkpoint: {output / CHECKPOINT_FILE})", flush=True)
        features = feature_matrix(epochs.signal, development)
        checkpoint_path = output / CHECKPOINT_FILE
        with (
            checkpoint_path.open("a", encoding="utf-8") as ckpt_handle,
            threadpool_limits(limits=1),
        ):
            tasks = (
                delayed(fit_subject_fold)(name, model, features, labels, subjects, fit, validation)
                for name, model, fit, validation in pending
            )
            for name, result in Parallel(
                n_jobs=args.jobs, prefer="threads", batch_size=1, return_as="generator_unordered",
            )(tasks):
                results_by_subject[name][result["subject_id"]] = result
                append_loso_checkpoint(ckpt_handle, name, result)
                count = len(results_by_subject[name])
                if count % 5 == 0 or count == len(folds):
                    elapsed = prior_seconds + (perf_counter() - started)
                    write_json(output / CHECKPOINT_META_FILE, {**expected_meta, "elapsed_seconds": elapsed})
                    print(f"{name}: {count}/{len(folds)} subjects scored ({elapsed:.1f}s elapsed)", flush=True)
    else:
        print("All folds already present in checkpoint; writing final report.", flush=True)

    total_seconds = prior_seconds + (perf_counter() - started)
    write_json(output / CHECKPOINT_META_FILE, {**expected_meta, "elapsed_seconds": total_seconds})

    report_models = {}
    summary = [
        "# STEW leave-one-subject-out validation", "",
        "Fixed classical models each fit on 37 development subjects and score the one left out. "
        "The saved held-out comparison uses models fit on all 38 development subjects. "
        "Each mean below gives subjects equal weight within its own cohort.", "",
        "| Fixed model | Development LOSO mean subject accuracy | Saved held-out mean subject accuracy |",
        "|---|---:|---:|",
    ]
    for name in models:
        per_subject = sorted(results_by_subject[name].values(), key=lambda entry: entry["subject_id"])
        held_out = baseline["models"][name]["held_out_per_subject"]
        loso_mean = float(np.mean([entry["accuracy"] for entry in per_subject]))
        held_out_mean = float(np.mean([entry["accuracy"] for entry in held_out]))
        report_models[name] = {
            "development_per_subject": per_subject,
            "development_mean_subject_accuracy": loso_mean,
            "held_out_per_subject": held_out,
            "held_out_mean_subject_accuracy": held_out_mean,
        }
        summary.append(f"| {name} | {loso_mean:.2%} | {held_out_mean:.2%} |")
    write_json(output / LOSO_REPORT, {
        "dataset": baseline["dataset"], "split_sha256": split_hash,
        "development_subjects": dev_subject_ids, "held_out_subjects": split["test"],
        "baseline_run": args.baseline_run.name, "models": report_models,
        "scikit_learn": version("scikit-learn"), "seconds": total_seconds,
    })
    (output / "README.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"LOSO comparison: {output / 'README.md'}", flush=True)


if __name__ == "__main__":
    main()
