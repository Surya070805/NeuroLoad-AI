"""Background worker threads for CPU model training outside API request threads."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter
from typing import Any
from uuid import uuid4

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

from backend.app.uploads import UploadRegistry
from ml.datasets.synthetic import generate_synthetic_epochs
from ml.features.temporal import extract_spectral_features, extract_temporal_features
from ml.preprocessing.continuous import PreprocessingConfig, preprocess_and_window
from ml.training.classical import classical_models


@dataclass
class TrainingJob:
    job_id: str
    model_name: str
    dataset_source: str
    status: str = "queued"
    progress: str = "Waiting for worker"
    created_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_utc: str | None = None
    elapsed_seconds: float | None = None
    metrics: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "model_name": self.model_name,
            "dataset_source": self.dataset_source,
            "status": self.status,
            "progress": self.progress,
            "created_utc": self.created_utc,
            "completed_utc": self.completed_utc,
            "elapsed_seconds": self.elapsed_seconds,
            "metrics": self.metrics,
            "error": self.error,
        }


def _evaluate_binary(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray | None) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "roc_auc": None,
    }
    if scores is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, scores)), 4)
    return metrics


class TrainingJobManager:
    """Manage local background training jobs using subject-wise validation."""

    def __init__(self, uploads: UploadRegistry, max_workers: int = 1) -> None:
        self._uploads = uploads
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="neuroload-train")
        self._lock = Lock()
        self._jobs: dict[str, TrainingJob] = {}

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [job.to_dict() for job in sorted(
                self._jobs.values(), key=lambda j: j.created_utc, reverse=True
            )]

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Training job not found: {job_id}")
            return self._jobs[job_id].to_dict()

    def start_job(
        self,
        *,
        model_name: str,
        dataset_id: str = "synthetic",
        window_seconds: float = 2.0,
        overlap: float = 0.5,
        bandpass_low_hz: float = 1.0,
        bandpass_high_hz: float = 45.0,
        notch_frequency_hz: float | None = 50.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        available = classical_models(extended=True)
        if model_name not in available:
            raise ValueError(f"Unsupported model '{model_name}'. Choose from {sorted(available)}")
        source_label = "Synthetic demo" if dataset_id == "synthetic" else f"Uploaded ({dataset_id})"
        job = TrainingJob(
            job_id=f"job-{uuid4().hex[:8]}",
            model_name=model_name,
            dataset_source=source_label,
        )
        with self._lock:
            self._jobs[job.job_id] = job
        self._executor.submit(
            self._run_job,
            job.job_id,
            model_name,
            dataset_id,
            window_seconds,
            overlap,
            bandpass_low_hz,
            bandpass_high_hz,
            notch_frequency_hz,
            seed,
        )
        return job.to_dict()

    def _update(self, job_id: str, **changes: Any) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for key, value in changes.items():
                setattr(job, key, value)

    def _run_job(
        self,
        job_id: str,
        model_name: str,
        dataset_id: str,
        window_seconds: float,
        overlap: float,
        bandpass_low_hz: float,
        bandpass_high_hz: float,
        notch_frequency_hz: float | None,
        seed: int,
    ) -> None:
        started = perf_counter()
        self._update(job_id, status="running", progress="Loading dataset")
        try:
            if dataset_id == "synthetic":
                synth = generate_synthetic_epochs(n_subjects=8, epochs_per_class=16, seed=seed)
                windows, labels, subjects = synth.signal, synth.labels, synth.subjects
                sampling_hz = float(synth.sampling_hz)
                validation_note = "Subject-disjoint GroupShuffleSplit (synthetic demo data)"
            else:
                recording = self._uploads.load_recording(dataset_id)
                if recording.labels is None:
                    raise ValueError("Uploaded dataset must include an integer 'label' column for training")
                config = PreprocessingConfig(
                    sampling_hz=recording.sampling_hz,
                    bandpass_low_hz=bandpass_low_hz,
                    bandpass_high_hz=bandpass_high_hz,
                    notch_frequency_hz=notch_frequency_hz,
                    filter_mode="streaming",
                    window_seconds=window_seconds,
                    overlap=overlap,
                )
                self._update(job_id, progress="Preprocessing and windowing")
                segmented = preprocess_and_window(
                    recording.signals, config, labels=recording.labels, subjects=recording.subject_ids
                )
                windows = segmented.windows
                labels = segmented.labels
                subjects = segmented.subjects
                sampling_hz = recording.sampling_hz
                if labels is None or len(np.unique(labels)) < 2:
                    raise ValueError("Segmented dataset must contain at least 2 label classes")
                if subjects is None or len(np.unique(subjects)) < 3:
                    raise ValueError(
                        "Subject-wise training requires 'subject_id' with at least 3 distinct subjects"
                    )
                validation_note = "Subject-disjoint GroupShuffleSplit (uploaded continuous recording)"

            self._update(job_id, progress="Extracting spectral and temporal features")
            spectral = extract_spectral_features(windows, sampling_hz)
            temporal = extract_temporal_features(windows)
            features = np.concatenate((spectral, temporal), axis=1)

            unique_subjects = np.unique(subjects)
            n_test = max(1, int(round(0.25 * len(unique_subjects))))
            splitter = GroupShuffleSplit(n_splits=1, test_size=n_test, random_state=seed)
            train_idx, test_idx = next(splitter.split(features, labels, groups=subjects))
            assert set(subjects[train_idx]).isdisjoint(set(subjects[test_idx])), "Subject leakage detected"

            self._update(job_id, progress=f"Fitting {model_name}")
            model = classical_models(extended=True)[model_name]
            model.fit(features[train_idx], labels[train_idx])
            y_pred = model.predict(features[test_idx])
            scores: np.ndarray | None = None
            if len(np.unique(labels)) == 2:
                if hasattr(model, "predict_proba"):
                    scores = model.predict_proba(features[test_idx])[:, 1]
                elif hasattr(model, "decision_function"):
                    scores = model.decision_function(features[test_idx])

            metrics = _evaluate_binary(labels[test_idx], y_pred, scores)
            metrics.update({
                "validation_strategy": validation_note,
                "train_subjects": int(len(np.unique(subjects[train_idx]))),
                "test_subjects": int(len(np.unique(subjects[test_idx]))),
                "train_windows": int(len(train_idx)),
                "test_windows": int(len(test_idx)),
                "feature_count": int(features.shape[1]),
                "sampling_hz": sampling_hz,
                "source_warning": (
                    "Metrics are from deterministic SYNTHETIC data — not real-world performance."
                    if dataset_id == "synthetic"
                    else "Metrics are computed strictly on held-out uploaded subjects."
                ),
            })
            self._update(
                job_id,
                status="completed",
                progress="Finished",
                completed_utc=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=round(perf_counter() - started, 3),
                metrics=metrics,
            )
        except Exception as error:
            self._update(
                job_id,
                status="failed",
                progress="Failed",
                completed_utc=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=round(perf_counter() - started, 3),
                error=str(error),
            )
