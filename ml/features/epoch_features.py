"""Fixed per-epoch preprocessing and spectral features for STEW."""

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, welch

from ml.datasets.stew_loader import SAMPLE_RATE

BANDPASS = (1, 45)
BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))
BAND_NAMES = ("delta", "theta", "alpha", "beta", "gamma")
FEATURE_LAYOUT = tuple(
    (channel, power, band, low, high)
    for channel in range(1, 15)
    for power in ("Log power", "Relative power")
    for band, (low, high) in zip(BAND_NAMES, BANDS, strict=True)
)
FEATURE_NAMES = tuple(
    f"Ch {channel} · {power} {band} ({low}–{high} Hz)"
    for channel, power, band, low, high in FEATURE_LAYOUT
)


def filter_epochs(epochs: np.ndarray) -> np.ndarray:
    """Apply the same causal bandpass to each independent STEW epoch.

    The fourth-order Butterworth bandpass is causal and resets at each epoch.
    Initialize the filter at the first sample's steady state per channel.
    The filtered epoch is independent of batch size and neighboring epochs.
    """
    if epochs.ndim != 3 or epochs.shape[1:] != (14, 256):
        raise ValueError("Expected EEG shaped (epochs, 14 channels, 256 samples)")
    if not np.isfinite(epochs).all():
        raise ValueError("EEG contains non-finite values")

    sos = butter(4, BANDPASS, btype="bandpass", fs=SAMPLE_RATE, output="sos")
    state = sosfilt_zi(sos)[:, None, None, :] * epochs[None, :, :, :1]
    filtered, _ = sosfilt(sos, epochs, axis=-1, zi=state)
    return filtered


def epoch_features(epochs: np.ndarray) -> np.ndarray:
    """Return log band powers and relative band powers for each epoch."""
    filtered = filter_epochs(epochs)
    frequencies, density = welch(filtered, fs=SAMPLE_RATE, nperseg=128, axis=-1)
    frequency_step = frequencies[1] - frequencies[0]
    powers = np.stack(
        [
            density[..., (frequencies >= low) & (frequencies < high)].sum(axis=-1)
            * frequency_step
            for low, high in BANDS
        ],
        axis=-1,
    )
    total = powers.sum(axis=-1, keepdims=True)
    relative = np.divide(powers, total, out=np.zeros_like(powers), where=total > 0)
    return np.concatenate((np.log1p(powers), relative), axis=-1).reshape(len(epochs), 140)


def feature_matrix(signal: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Read only the specified epochs and extract their features in bounded batches."""
    features = np.empty((len(rows), len(FEATURE_NAMES)), dtype=np.float64)
    for start in range(0, len(rows), 256):
        batch = rows[start:start + 256]
        features[start:start + len(batch)] = epoch_features(signal[batch])
    return features
