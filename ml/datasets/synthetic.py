"""Deterministic synthetic EEG generator for tests and clearly labeled demos."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SyntheticEEG:
    """Synthetic multi-subject EEG epochs clearly tagged as simulated data."""

    signal: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    sampling_hz: int
    channel_names: tuple[str, ...]
    source: str = "synthetic"


def generate_synthetic_epochs(
    *,
    n_subjects: int = 8,
    epochs_per_class: int = 12,
    n_channels: int = 14,
    n_samples: int = 256,
    sampling_hz: int = 128,
    seed: int = 42,
) -> SyntheticEEG:
    """Generate deterministic binary-labeled EEG epochs with distinct spectral profiles.

    Class 0 carries stronger alpha (10 Hz) activity; class 1 carries stronger
    theta (6 Hz) and beta (20 Hz) activity with subject-specific offsets so
    subject-grouped validation behaves realistically.
    """
    if n_subjects < 2 or epochs_per_class < 1 or n_channels < 1 or n_samples < 32:
        raise ValueError("Invalid synthetic dataset dimensions")
    if sampling_hz < 32:
        raise ValueError("sampling_hz must be at least 32 Hz for synthetic bands")

    rng = np.random.default_rng(seed)
    total = n_subjects * epochs_per_class * 2
    signal = np.empty((total, n_channels, n_samples), dtype=np.float32)
    labels = np.empty(total, dtype=np.int64)
    subjects = np.empty(total, dtype=np.int64)
    times = np.arange(n_samples, dtype=np.float64) / sampling_hz

    cursor = 0
    for subject_idx in range(1, n_subjects + 1):
        subject_gain = rng.uniform(0.75, 1.35, size=(n_channels, 1))
        subject_bias = rng.normal(0.0, 2.0, size=(n_channels, 1))
        for label in (0, 1):
            for _ in range(epochs_per_class):
                phases = rng.uniform(0, 2 * np.pi, size=(n_channels, 3, 1))
                alpha_amp = 14.0 if label == 0 else 6.0
                theta_amp = 6.0 if label == 0 else 13.0
                beta_amp = 4.0 if label == 0 else 10.0
                alpha = alpha_amp * np.sin(2 * np.pi * 10.0 * times + phases[:, 0])
                theta = theta_amp * np.sin(2 * np.pi * 6.0 * times + phases[:, 1])
                beta = beta_amp * np.sin(2 * np.pi * 20.0 * times + phases[:, 2])
                noise = rng.normal(0.0, 5.0, size=(n_channels, n_samples))
                signal[cursor] = (subject_gain * (alpha + theta + beta) + subject_bias + noise).astype(np.float32)
                labels[cursor] = label
                subjects[cursor] = subject_idx
                cursor += 1

    channel_names = tuple(f"sim_ch_{idx}" for idx in range(1, n_channels + 1))
    return SyntheticEEG(
        signal=signal,
        labels=labels,
        subjects=subjects,
        sampling_hz=sampling_hz,
        channel_names=channel_names,
    )


def generate_synthetic_continuous(
    *,
    n_subjects: int = 6,
    duration_seconds: float = 16.0,
    n_channels: int = 4,
    sampling_hz: int = 128,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...]]:
    """Generate a continuous synthetic EEG recording table for upload/windowing tests.

    Returns (samples, labels, subject_ids, timestamps, channel_names) where
    samples has shape (n_rows, n_channels).
    """
    n_per_subject = int(round(duration_seconds * sampling_hz))
    if n_per_subject < sampling_hz * 2:
        raise ValueError("duration_seconds must be at least 2 seconds")
    rng = np.random.default_rng(seed)
    all_samples: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_subjects: list[np.ndarray] = []
    all_times: list[np.ndarray] = []

    half = n_per_subject // 2
    for subject_id in range(1, n_subjects + 1):
        t = np.arange(n_per_subject, dtype=np.float64) / sampling_hz
        gain = rng.uniform(0.8, 1.2, size=(1, n_channels))
        block = np.empty((n_per_subject, n_channels), dtype=np.float32)
        labels = np.zeros(n_per_subject, dtype=np.int64)
        labels[half:] = 1
        for start, stop, label in ((0, half, 0), (half, n_per_subject, 1)):
            seg_t = t[start:stop, None]
            phases = rng.uniform(0, 2 * np.pi, size=(1, n_channels))
            freq_a = 10.0 if label == 0 else 6.0
            freq_b = 20.0 if label == 1 else 11.0
            wave = (12.0 * np.sin(2 * np.pi * freq_a * seg_t + phases)
                    + 6.0 * np.sin(2 * np.pi * freq_b * seg_t + phases * 0.5))
            noise = rng.normal(0.0, 4.0, size=(stop - start, n_channels))
            block[start:stop] = (wave * gain + noise).astype(np.float32)
        all_samples.append(block)
        all_labels.append(labels)
        all_subjects.append(np.full(n_per_subject, subject_id, dtype=np.int64))
        all_times.append(t)

    channel_names = tuple(f"sim_ch_{idx}" for idx in range(1, n_channels + 1))
    return (
        np.concatenate(all_samples, axis=0),
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_subjects, axis=0),
        np.concatenate(all_times, axis=0),
        channel_names,
    )
