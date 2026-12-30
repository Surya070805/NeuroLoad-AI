"""Safe continuous-recording loader and validator for CSV, Parquet, and HDF5."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SUPPORTED_EXTENSIONS = (".csv", ".parquet", ".h5", ".hdf5")
RESERVED_COLUMNS = frozenset({"subject_id", "session_id", "label", "timestamp", "workload_score"})


@dataclass(frozen=True)
class ContinuousRecording:
    """Validated continuous EEG recording loaded from CSV, Parquet, or HDF5."""

    signals: np.ndarray  # shape (n_samples, n_channels), float32
    channel_names: tuple[str, ...]
    sampling_hz: float
    subject_ids: np.ndarray | None
    session_ids: np.ndarray | None
    labels: np.ndarray | None
    timestamps: np.ndarray | None
    source_format: str
    metadata: dict[str, Any]


def _infer_sampling_hz(timestamps: np.ndarray | None, fallback_hz: float | None) -> float:
    if fallback_hz is not None:
        if not np.isfinite(fallback_hz) or fallback_hz <= 0:
            raise ValueError("sampling_hz must be a finite positive number")
        return float(fallback_hz)
    if timestamps is not None and len(timestamps) >= 2:
        diffs = np.diff(timestamps.astype(np.float64))
        positive = diffs[diffs > 0]
        if len(positive):
            fs = 1.0 / float(np.median(positive))
            if np.isfinite(fs) and fs > 0:
                return round(fs, 3)
    return 128.0


def _load_dataframe(path: Path) -> tuple[pd.DataFrame, str, dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path), "csv", {}
    if suffix == ".parquet":
        return pd.read_parquet(path), "parquet", {}
    if suffix in (".h5", ".hdf5"):
        try:
            import h5py  # type: ignore[import-not-found]
        except ImportError as error:
            raise ValueError(
                "HDF5 support requires optional dependency 'h5py'. Install it or upload CSV/Parquet."
            ) from error
        with h5py.File(path, "r") as handle:
            if "eeg" not in handle:
                keys = list(handle.keys())
                raise ValueError(f"HDF5 file must contain an 'eeg' dataset (found: {keys})")
            data = np.asarray(handle["eeg"], dtype=np.float32)
            if data.ndim != 2:
                raise ValueError(f"HDF5 'eeg' dataset must be 2D (samples, channels), got shape {data.shape}")
            attrs = dict(handle["eeg"].attrs)
            raw_names = attrs.get("channel_names")
            if raw_names is not None:
                names = [n.decode("utf-8") if isinstance(n, bytes) else str(n) for n in raw_names]
            else:
                names = [f"ch_{idx + 1}" for idx in range(data.shape[1])]
            if len(names) != data.shape[1]:
                raise ValueError("HDF5 channel_names length does not match signal columns")
            frame = pd.DataFrame(data, columns=names)
            for key in ("subject_id", "session_id", "label", "timestamp", "workload_score"):
                if key in handle:
                    frame[key] = np.asarray(handle[key])
            extra_meta: dict[str, Any] = {}
            if "sampling_hz" in attrs:
                extra_meta["sampling_hz"] = float(attrs["sampling_hz"])
            return frame, "hdf5", extra_meta
    raise ValueError(
        f"Unsupported file format '{suffix}'. Allowed formats: {', '.join(SUPPORTED_EXTENSIONS)}"
    )


def validate_and_load_continuous(
    path: Path,
    *,
    sampling_hz: float | None = None,
    channel_columns: list[str] | None = None,
) -> ContinuousRecording:
    """Load, validate, and summarize a continuous EEG file without using pickle."""
    if not path.is_file():
        raise FileNotFoundError(f"Recording file not found: {path.name}")
    frame, source_format, file_meta = _load_dataframe(path)
    if frame.empty:
        raise ValueError("Uploaded file contains no rows")

    if channel_columns is not None:
        missing = [col for col in channel_columns if col not in frame.columns]
        if missing:
            raise ValueError(f"Requested channel columns are missing: {missing}")
        channels = list(channel_columns)
    else:
        channels = [
            col for col in frame.columns
            if col not in RESERVED_COLUMNS and pd.api.types.is_numeric_dtype(frame[col])
        ]
    if not channels:
        raise ValueError(
            "No numeric EEG channel columns found. Provide numeric columns and optional "
            "'subject_id', 'session_id', 'label', 'timestamp' columns."
        )

    raw_signals = frame[channels].to_numpy(dtype=np.float64, copy=True)
    missing_values = int(np.isnan(raw_signals).sum())
    infinite_values = int(np.isinf(raw_signals).sum())
    duplicate_rows = int(frame.duplicated().sum())
    total_cells = int(raw_signals.size)

    # Identify completely empty or flatline channels before interpolation/reporting.
    missing_channels = [
        name for idx, name in enumerate(channels)
        if not np.isfinite(raw_signals[:, idx]).any()
    ]
    flatline_channels = [
        name for idx, name in enumerate(channels)
        if np.isfinite(raw_signals[:, idx]).any()
        and float(np.nanstd(raw_signals[:, idx])) < 1e-8
    ]

    # Validate optional metadata vectors.
    subject_ids: np.ndarray | None = None
    if "subject_id" in frame.columns:
        if frame["subject_id"].isna().any():
            raise ValueError("Column 'subject_id' contains missing values")
        subject_ids = frame["subject_id"].astype(str).to_numpy()

    session_ids: np.ndarray | None = None
    if "session_id" in frame.columns:
        if frame["session_id"].isna().any():
            raise ValueError("Column 'session_id' contains missing values")
        session_ids = frame["session_id"].astype(str).to_numpy()

    labels: np.ndarray | None = None
    label_distribution: dict[str, int] = {}
    if "label" in frame.columns:
        if frame["label"].isna().any():
            raise ValueError("Column 'label' contains missing values")
        label_series = frame["label"]
        if not pd.api.types.is_integer_dtype(label_series):
            try:
                converted = label_series.astype(np.int64)
            except (TypeError, ValueError) as error:
                raise ValueError("Column 'label' must contain integer class codes") from error
            if not np.allclose(label_series.astype(float), converted):
                raise ValueError("Column 'label' must contain integer class codes")
            labels = converted.to_numpy()
        else:
            labels = label_series.to_numpy(dtype=np.int64)
        unique, counts = np.unique(labels, return_counts=True)
        label_distribution = {str(int(k)): int(v) for k, v in zip(unique, counts, strict=True)}

    timestamps: np.ndarray | None = None
    if "timestamp" in frame.columns:
        if frame["timestamp"].isna().any():
            raise ValueError("Column 'timestamp' contains missing values")
        try:
            timestamps = frame["timestamp"].to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("Column 'timestamp' must contain numeric seconds") from error
        if not np.isfinite(timestamps).all():
            raise ValueError("Column 'timestamp' contains non-finite values")

    resolved_fs = _infer_sampling_hz(timestamps, sampling_hz or file_meta.get("sampling_hz"))

    # Replace non-finite values only in the returned quality summary stats; reject if >25% invalid.
    invalid_ratio = (missing_values + infinite_values) / max(1, total_cells)
    if invalid_ratio > 0.25:
        raise ValueError(
            f"Too many missing or non-finite EEG samples ({invalid_ratio:.1%} > 25% limit)"
        )

    clean_signals = raw_signals.copy()
    if missing_values or infinite_values:
        for ch_idx in range(clean_signals.shape[1]):
            col = clean_signals[:, ch_idx]
            finite = np.isfinite(col)
            if finite.any() and not finite.all():
                col[~finite] = float(np.median(col[finite]))
            elif not finite.any():
                col[:] = 0.0

    finite_quality = max(0.0, 1.0 - invalid_ratio)
    flat_penalty = 0.5 * (len(flatline_channels) / len(channels))
    missing_ch_penalty = len(missing_channels) / len(channels)
    quality_score = round(float(np.clip(finite_quality - flat_penalty - missing_ch_penalty, 0.0, 1.0)), 4)

    preview_rows = frame.head(10).replace({np.nan: None}).to_dict(orient="records")
    subject_count = int(len(np.unique(subject_ids))) if subject_ids is not None else 1
    session_count = int(len(np.unique(session_ids))) if session_ids is not None else 1
    duration_seconds = round(float(len(clean_signals) / resolved_fs), 3)

    metadata: dict[str, Any] = {
        "rows": int(len(clean_signals)),
        "channels": len(channels),
        "channel_names": channels,
        "sampling_hz": resolved_fs,
        "duration_seconds": duration_seconds,
        "source_format": source_format,
        "subject_count": subject_count,
        "subjects": sorted(np.unique(subject_ids).tolist()) if subject_ids is not None else [],
        "session_count": session_count,
        "has_labels": labels is not None,
        "label_distribution": label_distribution,
        "has_timestamps": timestamps is not None,
        "missing_values": missing_values,
        "infinite_values": infinite_values,
        "duplicate_rows": duplicate_rows,
        "missing_channels": missing_channels,
        "flatline_channels": flatline_channels,
        "signal_quality_score": quality_score,
        "channel_stats": [
            {
                "channel": name,
                "mean": round(float(clean_signals[:, idx].mean()), 4),
                "std": round(float(clean_signals[:, idx].std()), 4),
                "min": round(float(clean_signals[:, idx].min()), 4),
                "max": round(float(clean_signals[:, idx].max()), 4),
            }
            for idx, name in enumerate(channels)
        ],
        "preview": preview_rows,
    }
    return ContinuousRecording(
        signals=clean_signals.astype(np.float32),
        channel_names=tuple(channels),
        sampling_hz=resolved_fs,
        subject_ids=subject_ids,
        session_ids=session_ids,
        labels=labels,
        timestamps=timestamps,
        source_format=source_format,
        metadata=metadata,
    )
