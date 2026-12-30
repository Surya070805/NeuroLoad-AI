"""Configurable EEG preprocessing and sliding-window segmentation pipeline."""

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, sosfiltfilt, tf2sos

FilterMode = Literal["offline", "streaming"]
NormalizeMode = Literal["none", "zscore", "robust"]


@dataclass(frozen=True)
class PreprocessingConfig:
    """Validated preprocessing settings shared by offline batch and streaming modes."""

    sampling_hz: float = 128.0
    bandpass_low_hz: float = 1.0
    bandpass_high_hz: float = 45.0
    notch_frequency_hz: float | None = 50.0
    notch_q: float = 30.0
    filter_order: int = 4
    filter_mode: FilterMode = "streaming"
    rereference_car: bool = False
    normalize: NormalizeMode = "none"
    window_seconds: float = 4.0
    overlap: float = 0.5
    artifact_std_threshold: float = 5.0
    artifact_max_abs: float = 500.0

    def validate(self) -> list[str]:
        """Validate settings against Nyquist and return any non-fatal warnings."""
        warnings: list[str] = []
        if not np.isfinite(self.sampling_hz) or self.sampling_hz <= 0:
            raise ValueError("sampling_hz must be positive")
        nyquist = self.sampling_hz / 2.0
        if not (0 < self.bandpass_low_hz < self.bandpass_high_hz < nyquist):
            raise ValueError(
                f"Bandpass [{self.bandpass_low_hz}, {self.bandpass_high_hz}] Hz must satisfy "
                f"0 < low < high < Nyquist ({nyquist:.2f} Hz)"
            )
        if self.notch_frequency_hz is not None:
            if not (0 < self.notch_frequency_hz < nyquist):
                raise ValueError(
                    f"Notch frequency {self.notch_frequency_hz} Hz must lie strictly between "
                    f"0 and Nyquist ({nyquist:.2f} Hz)"
                )
            if self.notch_frequency_hz > 0.9 * nyquist:
                warnings.append(
                    f"Notch frequency {self.notch_frequency_hz} Hz is close to Nyquist ({nyquist:.2f} Hz)."
                )
        if self.filter_order < 1 or self.filter_order > 8:
            raise ValueError("filter_order must be between 1 and 8")
        if self.filter_mode not in ("offline", "streaming"):
            raise ValueError("filter_mode must be 'offline' or 'streaming'")
        if self.normalize not in ("none", "zscore", "robust"):
            raise ValueError("normalize must be 'none', 'zscore', or 'robust'")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if not (0.0 <= self.overlap < 1.0):
            raise ValueError("overlap must lie in [0.0, 1.0)")
        if self.artifact_std_threshold <= 0 or self.artifact_max_abs <= 0:
            raise ValueError("Artifact thresholds must be positive")
        return warnings


@dataclass(frozen=True)
class WindowedResult:
    """Segmented EEG windows plus per-window metadata and quality scores."""

    windows: np.ndarray  # shape (n_windows, n_channels, n_samples), float32
    labels: np.ndarray | None
    subjects: np.ndarray | None
    quality_scores: np.ndarray  # shape (n_windows,), float32 in [0, 1]
    artifact_flags: np.ndarray  # shape (n_windows,), bool
    start_indices: np.ndarray  # sample index in original recording
    config: dict[str, Any]
    warnings: tuple[str, ...]


def build_filter_sos(config: PreprocessingConfig) -> np.ndarray:
    """Construct combined bandpass + optional notch second-order sections."""
    config.validate()
    sections = [
        butter(
            config.filter_order,
            (config.bandpass_low_hz, config.bandpass_high_hz),
            btype="bandpass",
            fs=config.sampling_hz,
            output="sos",
        )
    ]
    if config.notch_frequency_hz is not None:
        b, a = iirnotch(config.notch_frequency_hz, config.notch_q, fs=config.sampling_hz)
        sections.append(tf2sos(b, a))
    return np.vstack(sections)


def filter_signal(
    signal: np.ndarray,
    config: PreprocessingConfig,
    *,
    state: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Filter signal shaped (samples, channels) in offline or causal streaming mode."""
    if signal.ndim != 2:
        raise ValueError("Expected signal shaped (samples, channels)")
    if not np.isfinite(signal).all():
        raise ValueError("Signal contains non-finite values")
    data = signal.astype(np.float64, copy=True)
    if config.rereference_car and data.shape[1] >= 2:
        data = data - data.mean(axis=1, keepdims=True)

    sos = build_filter_sos(config)
    if config.filter_mode == "offline":
        min_len = 3 * (2 * len(sos) + 1)
        if data.shape[0] <= min_len:
            raise ValueError(
                f"Signal length ({data.shape[0]}) too short for offline zero-phase filtering "
                f"(need > {min_len} samples); use filter_mode='streaming' instead."
            )
        return sosfiltfilt(sos, data, axis=0), None

    zi = state
    if zi is None:
        zi = sosfilt_zi(sos)[:, :, None] * data[None, :1, :]
    filtered, next_state = sosfilt(sos, data, axis=0, zi=zi)
    return filtered, next_state


def fit_channel_scaler(
    windows: np.ndarray, mode: NormalizeMode = "zscore",
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel location/scale strictly on training windows (N, C, T)."""
    if windows.ndim != 3:
        raise ValueError("Expected windows shaped (n_windows, n_channels, n_samples)")
    if mode == "none":
        n_channels = windows.shape[1]
        return np.zeros((1, n_channels, 1), dtype=np.float64), np.ones((1, n_channels, 1), dtype=np.float64)
    if mode == "robust":
        center = np.median(windows, axis=(0, 2), keepdims=True)
        q75 = np.percentile(windows, 75, axis=(0, 2), keepdims=True)
        q25 = np.percentile(windows, 25, axis=(0, 2), keepdims=True)
        scale = np.where((q75 - q25) > 1e-8, q75 - q25, 1.0)
        return center, scale
    center = windows.mean(axis=(0, 2), keepdims=True)
    scale = windows.std(axis=(0, 2), keepdims=True)
    scale = np.where(scale > 1e-8, scale, 1.0)
    return center, scale


def apply_channel_scaler(
    windows: np.ndarray, center: np.ndarray, scale: np.ndarray,
) -> np.ndarray:
    """Apply previously fitted per-channel normalization parameters."""
    return (windows - center) / scale


def score_window_quality(
    window: np.ndarray, config: PreprocessingConfig,
) -> tuple[float, bool, dict[str, Any]]:
    """Compute a 0..1 signal quality score and artifact flags for one (C, T) window."""
    if window.ndim != 2:
        raise ValueError("Expected window shaped (channels, samples)")
    finite_ratio = float(np.isfinite(window).mean())
    if finite_ratio < 1.0:
        return round(max(0.0, finite_ratio * 0.5), 4), True, {
            "non_finite": True,
            "flatline_channels": [],
            "high_amplitude_channels": [],
            "max_abs": None,
        }
    stds = window.std(axis=-1)
    max_abs_per_ch = np.abs(window).max(axis=-1)
    flatline = np.flatnonzero(stds < 1e-6).tolist()
    global_std = float(np.median(stds)) if len(stds) else 1.0
    threshold = max(config.artifact_max_abs, config.artifact_std_threshold * max(global_std, 1.0))
    high_amp = np.flatnonzero(max_abs_per_ch > threshold).tolist()
    n_ch = max(1, window.shape[0])
    penalty = 0.5 * (len(flatline) / n_ch) + 0.5 * (len(high_amp) / n_ch)
    score = float(np.clip(1.0 - penalty, 0.0, 1.0))
    flagged = bool(flatline or high_amp)
    return round(score, 4), flagged, {
        "non_finite": False,
        "flatline_channels": flatline,
        "high_amplitude_channels": high_amp,
        "max_abs": round(float(max_abs_per_ch.max()), 3) if len(max_abs_per_ch) else 0.0,
    }


def preprocess_and_window(
    signals: np.ndarray,
    config: PreprocessingConfig,
    *,
    labels: np.ndarray | None = None,
    subjects: np.ndarray | None = None,
) -> WindowedResult:
    """Filter a continuous recording (respecting subject boundaries) and segment windows."""
    warnings = list(config.validate())
    if signals.ndim != 2:
        raise ValueError("Expected continuous signals shaped (n_samples, n_channels)")
    window_samples = int(round(config.window_seconds * config.sampling_hz))
    step_samples = max(1, int(round(window_samples * (1.0 - config.overlap))))
    if window_samples < 8:
        raise ValueError("Window duration yields fewer than 8 samples")

    # Segment within each contiguous subject block so no window crosses subjects.
    if subjects is not None:
        changes = np.flatnonzero(subjects[1:] != subjects[:-1]) + 1
        starts = np.concatenate(([0], changes))
        stops = np.concatenate((changes, [len(signals)]))
    else:
        starts = np.array([0])
        stops = np.array([len(signals)])

    windows_list: list[np.ndarray] = []
    labels_list: list[int] = []
    subjects_list: list[Any] = []
    quality_list: list[float] = []
    artifact_list: list[bool] = []
    index_list: list[int] = []

    for seg_start, seg_stop in zip(starts, stops, strict=True):
        block = signals[seg_start:seg_stop]
        if len(block) < window_samples:
            warnings.append(
                f"Skipped segment [{seg_start}:{seg_stop}] shorter than {window_samples} samples."
            )
            continue
        filtered_block, _ = filter_signal(block, config)
        for offset in range(0, len(filtered_block) - window_samples + 1, step_samples):
            abs_start = int(seg_start + offset)
            abs_stop = abs_start + window_samples
            win = filtered_block[offset:offset + window_samples].T.astype(np.float32)
            score, flagged, _ = score_window_quality(win, config)
            windows_list.append(win)
            quality_list.append(score)
            artifact_list.append(flagged)
            index_list.append(abs_start)
            if labels is not None:
                # Assign majority class inside the window; drop mixed windows only if desired.
                win_labels = labels[abs_start:abs_stop]
                vals, counts = np.unique(win_labels, return_counts=True)
                labels_list.append(int(vals[counts.argmax()]))
            if subjects is not None:
                subjects_list.append(subjects[abs_start])

    if not windows_list:
        raise ValueError(
            f"No valid windows produced with window_seconds={config.window_seconds} and "
            f"sampling_hz={config.sampling_hz} (need at least {window_samples} samples per segment)."
        )

    windows_arr = np.stack(windows_list, axis=0)
    return WindowedResult(
        windows=windows_arr,
        labels=np.array(labels_list, dtype=np.int64) if labels is not None else None,
        subjects=np.array(subjects_list) if subjects is not None else None,
        quality_scores=np.array(quality_list, dtype=np.float32),
        artifact_flags=np.array(artifact_list, dtype=bool),
        start_indices=np.array(index_list, dtype=np.int64),
        config=asdict(config),
        warnings=tuple(warnings),
    )
