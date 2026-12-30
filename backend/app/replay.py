"""Read recorded STEW epochs and run the same CNN inference used in evaluation."""

from hashlib import file_digest, sha256
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch

from backend.app.sessions import loso_comparison
from ml.datasets.stew_loader import FILE_HASHES, REVISION, SAMPLE_RATE, load_stew
from ml.explainability.forest_importance import MODEL_NAME, REPORT_NAME
from ml.explainability.logistic_shap import LogisticShap
from ml.features.epoch_features import filter_epochs
from ml.models.cnn import load_checkpoint
from ml.training.validation import partition_rows


class RecordedReplay:
    """Serve stored held-out epochs in export row order using the saved CNN."""

    def __init__(
        self, data_directory: Path, run_directory: Path, baseline_directory: Path | None = None,
        explanation_directory: Path | None = None,
        forest_directory: Path | None = None,
        loso_directory: Path | None = None,
    ) -> None:
        self.epochs = load_stew(data_directory)
        self.report = json.loads((run_directory / "report.json").read_text(encoding="utf-8"))
        dataset = self.report["dataset"]
        if dataset["revision"] != REVISION or dataset["file_sha256"] != FILE_HASHES:
            raise ValueError("CNN report does not match this STEW export")
        split_bytes = (run_directory / "split.json").read_bytes()
        split = json.loads(split_bytes)
        partitions = partition_rows(self.epochs.labels, self.epochs.subjects, split)
        rows = partitions["test"]
        self.models = self.report["models"]
        if baseline_directory is not None:
            baseline = self.matching_report(baseline_directory, split)
            self.models = baseline["models"] | {"1d_cnn": self.models["1d_cnn"]}
        self.development_loso = None
        if loso_directory is not None:
            self.development_loso = loso_comparison(
                loso_directory, dataset, split_bytes, self.models, self.epochs.labels,
                self.epochs.subjects, np.sort(np.concatenate((partitions["train"], partitions["validation"]))),
            )
        self.subject_rows = {
            subject: rows[self.epochs.subjects[rows] == subject]
            for subject in sorted(split["test"])
        }
        self.model = load_checkpoint(run_directory / "cnn.pt")
        self.explainer = None
        self.feature_importance = None
        if explanation_directory is not None:
            explanation_report = self.matching_report(explanation_directory, split)
            scores = self.models["logistic_regression"]["held_out"]
            if explanation_report["models"]["logistic_regression"]["held_out"] != scores:
                raise ValueError("Logistic-regression report differs from the displayed comparison")
            pipeline = joblib.load(explanation_directory / "logistic_regression.joblib")
            development_epochs = len(partitions["train"]) + len(partitions["validation"])
            self.explainer = LogisticShap(pipeline, development_epochs)
            importance = self.explainer.global_importance(
                self.epochs.signal, self.epochs.labels, rows, scores["accuracy"]
            )
            self.feature_importance = {
                "held_out_subjects": len(split["test"]),
                "held_out_epochs": len(rows),
                "background_subjects": len(split["train"]) + len(split["validation"]),
                "features": importance,
            }
        self.forest_importance = None
        if forest_directory is not None:
            forest_scores = self.matching_report(forest_directory, split)["models"]["random_forest"]
            importance = json.loads((forest_directory / REPORT_NAME).read_text(encoding="utf-8"))
            split_hash = sha256((forest_directory / "split.json").read_bytes()).hexdigest()
            with (forest_directory / MODEL_NAME).open("rb") as checkpoint:
                model_hash = file_digest(checkpoint, "sha256").hexdigest()
            if (
                forest_scores["held_out"] != self.models.get("random_forest", {}).get("held_out")
                or importance["dataset"] != dataset
                or importance["split_sha256"] != split_hash
                or importance["model_sha256"] != model_hash
                or importance["held_out_subjects"] != split["test"]
                or importance["held_out_epochs"] != len(rows)
                or importance["baseline_balanced_accuracy"] != forest_scores["held_out"]["balanced_accuracy"]
            ):
                raise ValueError("Random Forest importance does not match the displayed model and held-out split")
            self.forest_importance = importance

    def matching_report(self, directory: Path, split: dict) -> dict:
        """Read an evaluation report only if it uses the replay subject split."""
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        report_split = json.loads((directory / "split.json").read_text(encoding="utf-8"))
        if (
            report["dataset"] != self.report["dataset"]
            or report["partitions"] != self.report["partitions"]
            or report_split != split
        ):
            raise ValueError("Reports must use the same dataset and saved subject split")
        return report

    def summary(self) -> dict:
        """Return dashboard metadata and the actual evaluation results."""
        total, channels, samples = self.epochs.signal.shape
        return {
            "source": "Recorded STEW",
            "revision": REVISION,
            "sampling_hz": SAMPLE_RATE,
            "epoch_seconds": samples / SAMPLE_RATE,
            "channels": channels,
            "epochs": total,
            "explainability": self.explainer is not None,
            "forest_importance": self.forest_importance is not None,
            "partitions": self.report["partitions"],
            "held_out_subjects": [
                {"id": subject, "epochs": len(rows)}
                for subject, rows in self.subject_rows.items()
            ],
            "models": {
                name: {"validation": result["validation"], "held_out": result["held_out"]}
                for name, result in self.models.items()
            },
            "training_history": self.report["history"],
        }

    def explain_epoch(self, subject: int, offset: int) -> dict:
        """Explain the logistic-regression prediction for a held-out replay epoch."""
        if self.explainer is None:
            raise ValueError("Logistic-regression explainability is unavailable")
        row = self.subject_rows[subject][offset]
        return {
            "subject_id": subject,
            "offset": offset,
            **self.explainer.explain_epoch(self.epochs.signal[row]),
        }

    @torch.inference_mode()
    def frame(self, subject: int, offset: int) -> dict:
        """Return one independently filtered epoch and its CNN prediction."""
        row = self.subject_rows[subject][offset]
        epoch = self.epochs.signal[row]
        started = perf_counter()
        filtered = filter_epochs(epoch[None]).astype(np.float32)
        probabilities = self.model(torch.from_numpy(filtered)).softmax(dim=1).numpy()[0]
        elapsed_ms = (perf_counter() - started) * 1000
        return {
            "type": "epoch",
            "source": "Recorded STEW",
            "subject_id": subject,
            "offset": offset,
            "epoch_count": len(self.subject_rows[subject]),
            "sampling_hz": SAMPLE_RATE,
            "signal": epoch.tolist(),
            "prediction": int(probabilities.argmax()),
            "probabilities": probabilities.tolist(),
            "reference": int(self.epochs.labels[row]),
            "processing_ms": elapsed_ms,
        }
