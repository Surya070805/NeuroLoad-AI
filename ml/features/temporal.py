"""Time-domain and combined EEG feature extraction with Parquet export."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis, skew

TEMPORAL_STAT_NAMES = (
    "mean",
    "std",
    "variance",
    "rms",
    "skewness",
    "kurtosis",
    "hjorth_activity",
    "hjorth_mobility",
    "hjorth_complexity",
)
DEFAULT_BANDS = ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))
DEFAULT_BAND_NAMES = ("delta", "theta", "alpha", "beta", "gamma")


def temporal_feature_names(channel_names: tuple[str, ...]) -> list[str]:
    """Return ordered column names for time-domain features."""
    return [f"{ch}_{stat}" for ch in channel_names for stat in TEMPORAL_STAT_NAMES]


def spectral_feature_names(channel_names: tuple[str, ...]) -> list[str]:
    """Return ordered column names for Welch spectral features."""
    names: list[str] = []
    for ch in channel_names:
        for band in DEFAULT_BAND_NAMES:
            names.append(f"{ch}_abs_{band}")
        for band in DEFAULT_BAND_NAMES:
            names.append(f"{ch}_rel_{band}")
        names.extend((f"{ch}_theta_alpha_ratio", f"{ch}_beta_alpha_ratio", f"{ch}_spectral_entropy"))
    return names


def extract_temporal_features(windows: np.ndarray) -> np.ndarray:
    """Extract 9 time-domain features per channel from windows shaped (N, C, T)."""
    if windows.ndim != 3:
        raise ValueError("Expected windows shaped (n_windows, n_channels, n_samples)")
    data = windows.astype(np.float64, copy=False)
    eps = 1e-12

    mean = data.mean(axis=-1)
    std = data.std(axis=-1)
    var = data.var(axis=-1)
    rms = np.sqrt(np.mean(data * data, axis=-1))

    # Avoid warnings and NaNs on constant channels.
    centered = data - mean[..., None]
    safe_std = np.where(std > eps, std, 1.0)
    skewness = np.where(std > eps, skew(centered, axis=-1, bias=True), 0.0)
    kurt = np.where(std > eps, kurtosis(centered, axis=-1, bias=True), 0.0)
    skewness = np.nan_to_num(skewness, nan=0.0, posinf=0.0, neginf=0.0)
    kurt = np.nan_to_num(kurt, nan=0.0, posinf=0.0, neginf=0.0)

    # Hjorth parameters.
    activity = var
    d1 = np.diff(data, axis=-1)
    d2 = np.diff(d1, axis=-1)
    var_d1 = d1.var(axis=-1)
    var_d2 = d2.var(axis=-1)
    mobility = np.sqrt(np.divide(var_d1, activity, out=np.zeros_like(var_d1), where=activity > eps))
    mobility_d1 = np.sqrt(np.divide(var_d2, var_d1, out=np.zeros_like(var_d2), where=var_d1 > eps))
    complexity = np.divide(mobility_d1, mobility, out=np.zeros_like(mobility_d1), where=mobility > eps)

    stacked = np.stack((mean, std, var, rms, skewness, kurt, activity, mobility, complexity), axis=-1)
    stacked = np.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)
    return stacked.reshape(len(windows), -1)


def extract_spectral_features(
    windows: np.ndarray,
    sampling_hz: float,
    bands: tuple[tuple[float, float], ...] = DEFAULT_BANDS,
) -> np.ndarray:
    """Extract band powers, ratios, and spectral entropy from windows (N, C, T)."""
    if windows.ndim != 3:
        raise ValueError("Expected windows shaped (n_windows, n_channels, n_samples)")
    nperseg = min(windows.shape[-1], max(32, int(round(sampling_hz))))
    freqs, psd = welch(windows.astype(np.float64, copy=False), fs=sampling_hz, nperseg=nperseg, axis=-1)
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    eps = 1e-12

    band_powers = []
    for low, high in bands:
        mask = (freqs >= low) & (freqs < high)
        if mask.any():
            bp = psd[..., mask].sum(axis=-1) * df
        else:
            bp = np.zeros(windows.shape[:2], dtype=np.float64)
        band_powers.append(np.maximum(bp, 0.0))
    abs_pow = np.stack(band_powers, axis=-1)
    total = abs_pow.sum(axis=-1, keepdims=True)
    rel_pow = np.divide(abs_pow, total, out=np.zeros_like(abs_pow), where=total > eps)

    theta = abs_pow[..., 1]
    alpha = abs_pow[..., 2]
    beta = abs_pow[..., 3]
    theta_alpha = np.divide(theta, alpha, out=np.zeros_like(theta), where=alpha > eps)
    beta_alpha = np.divide(beta, alpha, out=np.zeros_like(beta), where=alpha > eps)

    psd_sum = psd.sum(axis=-1, keepdims=True)
    norm_psd = np.divide(psd, psd_sum, out=np.zeros_like(psd), where=psd_sum > eps)
    safe_log = np.where(norm_psd > eps, np.log2(np.maximum(norm_psd, eps)), 0.0)
    raw_entropy = -(norm_psd * safe_log).sum(axis=-1)
    max_entropy = np.log2(max(2, psd.shape[-1]))
    spectral_entropy = np.clip(raw_entropy / max_entropy, 0.0, 1.0)

    combined = np.concatenate(
        (
            abs_pow,
            rel_pow,
            theta_alpha[..., None],
            beta_alpha[..., None],
            spectral_entropy[..., None],
        ),
        axis=-1,
    )
    combined = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)
    return combined.reshape(len(windows), -1)


def compute_psd_summary(
    epoch: np.ndarray, sampling_hz: float,
) -> dict:
    """Return Welch PSD curve and band powers for a single channel (T,)."""
    if epoch.ndim != 1:
        raise ValueError("Expected 1D channel array")
    nperseg = min(len(epoch), max(32, int(round(sampling_hz))))
    freqs, psd = welch(epoch.astype(np.float64, copy=False), fs=sampling_hz, nperseg=nperseg)
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    powers: dict[str, float] = {}
    for name, (low, high) in zip(DEFAULT_BAND_NAMES, DEFAULT_BANDS, strict=True):
        mask = (freqs >= low) & (freqs < high)
        powers[name] = round(float(psd[mask].sum() * df), 6) if mask.any() else 0.0
    total = sum(powers.values())
    relative = {
        name: round(value / total, 5) if total > 1e-12 else 0.0
        for name, value in powers.items()
    }
    return {
        "frequencies_hz": [round(float(f), 3) for f in freqs],
        "psd": [round(float(p), 6) for p in psd],
        "band_power_abs": powers,
        "band_power_rel": relative,
    }


def extract_combined_features_df(
    windows: np.ndarray,
    sampling_hz: float,
    channel_names: tuple[str, ...],
    *,
    labels: np.ndarray | None = None,
    subjects: np.ndarray | None = None,
    quality_scores: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build a tidy Parquet-ready feature DataFrame with spectral and temporal features."""
    spectral = extract_spectral_features(windows, sampling_hz)
    temporal = extract_temporal_features(windows)
    columns = spectral_feature_names(channel_names) + temporal_feature_names(channel_names)
    frame = pd.DataFrame(np.concatenate((spectral, temporal), axis=1), columns=columns)
    if subjects is not None:
        frame.insert(0, "subject_id", subjects)
    if labels is not None:
        frame.insert(1 if subjects is not None else 0, "label", labels)
    if quality_scores is not None:
        frame["quality_score"] = quality_scores
    return frame


def save_features_parquet(frame: pd.DataFrame, output_path: Path) -> Path:
    """Persist extracted window features to Parquet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(output_path, index=False)
    return output_path
