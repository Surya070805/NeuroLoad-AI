"""Optional peripheral physiological feature extraction and timestamp alignment.

Uses NeuroKit2 when installed and falls back cleanly to documented SciPy signal
processing otherwise. Modalities with insufficient duration, sampling rate, or
signal quality are explicitly disabled rather than fabricated.
"""

from importlib.util import find_spec
from typing import Any

import numpy as np
from scipy.signal import butter, find_peaks, savgol_filter, sosfiltfilt

HAS_NEUROKIT = bool(find_spec("neurokit2"))


def available_physiological_backends() -> dict[str, Any]:
    """Report which optional physiological processing libraries are installed."""
    return {
        "neurokit2_installed": HAS_NEUROKIT,
        "active_backend": "neurokit2" if HAS_NEUROKIT else "scipy_fallback",
        "modalities": ["ecg", "ppg", "eda", "temperature", "imu"],
    }


def _check_1d_signal(
    signal: np.ndarray,
    sampling_hz: float,
    *,
    min_hz: float,
    min_seconds: float,
    name: str,
) -> tuple[np.ndarray | None, str | None]:
    arr = np.asarray(signal, dtype=np.float64).reshape(-1)
    if sampling_hz < min_hz:
        return None, f"{name} requires >= {min_hz:.0f} Hz (got {sampling_hz:.1f} Hz)"
    min_samples = int(np.ceil(min_hz * min_seconds)) if sampling_hz < min_hz else int(np.ceil(sampling_hz * min_seconds))
    if len(arr) < min_samples:
        return None, f"{name} requires >= {min_seconds:.1f}s ({min_samples} samples, got {len(arr)})"
    if not np.isfinite(arr).all():
        return None, f"{name} contains non-finite samples"
    if float(arr.std()) < 1e-8:
        return None, f"{name} signal is flatline (zero variance)"
    return arr, None


def extract_ecg_features(signal: np.ndarray, sampling_hz: float) -> dict[str, Any]:
    """Extract HR, RMSSD, and SDNN from an ECG window (>= 10 s, >= 50 Hz)."""
    arr, reason = _check_1d_signal(signal, sampling_hz, min_hz=50.0, min_seconds=10.0, name="ECG")
    if arr is None:
        return {"available": False, "modality": "ecg", "reason": reason}

    if HAS_NEUROKIT:
        import neurokit2 as nk  # type: ignore[import-not-found]
        cleaned = nk.ecg_clean(arr, sampling_rate=int(round(sampling_hz)))
        _, info = nk.ecg_peaks(cleaned, sampling_rate=int(round(sampling_hz)))
        rpeaks = np.asarray(info.get("ECG_R_Peaks", []), dtype=np.int64)
        backend = "neurokit2"
    else:
        high = min(40.0, 0.45 * sampling_hz)
        sos = butter(3, (5.0, min(15.0, high)), btype="bandpass", fs=sampling_hz, output="sos")
        filtered = sosfiltfilt(sos, arr)
        env = filtered ** 2
        distance = max(1, int(round(0.35 * sampling_hz)))
        prominence = max(1e-6, 0.5 * float(np.std(env)))
        rpeaks, _ = find_peaks(env, distance=distance, prominence=prominence)
        backend = "scipy_fallback"

    if len(rpeaks) < 3:
        return {
            "available": False,
            "modality": "ecg",
            "backend": backend,
            "reason": f"Insufficient R-peaks detected ({len(rpeaks)} < 3)",
        }
    rr_ms = np.diff(rpeaks) / sampling_hz * 1000.0
    valid_rr = rr_ms[(rr_ms >= 300.0) & (rr_ms <= 2000.0)]
    if len(valid_rr) < 2:
        return {"available": False, "modality": "ecg", "backend": backend, "reason": "No physiologically plausible RR intervals"}
    diff_rr = np.diff(valid_rr)
    return {
        "available": True,
        "modality": "ecg",
        "backend": backend,
        "r_peak_count": int(len(rpeaks)),
        "heart_rate_bpm": round(float(60000.0 / valid_rr.mean()), 3),
        "sdnn_ms": round(float(valid_rr.std(ddof=1)), 3),
        "rmssd_ms": round(float(np.sqrt(np.mean(diff_rr ** 2))), 3),
    }


def extract_ppg_features(signal: np.ndarray, sampling_hz: float) -> dict[str, Any]:
    """Extract pulse rate, pulse amplitude, and quality from PPG (>= 8 s, >= 25 Hz)."""
    arr, reason = _check_1d_signal(signal, sampling_hz, min_hz=25.0, min_seconds=8.0, name="PPG")
    if arr is None:
        return {"available": False, "modality": "ppg", "reason": reason}

    high = min(5.0, 0.45 * sampling_hz)
    sos = butter(3, (0.5, high), btype="bandpass", fs=sampling_hz, output="sos")
    filtered = sosfiltfilt(sos, arr)
    distance = max(1, int(round(0.35 * sampling_hz)))
    peaks, props = find_peaks(filtered, distance=distance, prominence=max(1e-6, 0.3 * float(filtered.std())))
    if len(peaks) < 3:
        return {"available": False, "modality": "ppg", "reason": f"Insufficient pulse peaks ({len(peaks)} < 3)"}
    ibi_s = np.diff(peaks) / sampling_hz
    valid = ibi_s[(ibi_s >= 0.3) & (ibi_s <= 2.0)]
    if len(valid) < 2:
        return {"available": False, "modality": "ppg", "reason": "No valid inter-beat intervals"}
    cv = float(valid.std() / max(valid.mean(), 1e-6))
    quality = float(np.clip(1.0 - cv, 0.0, 1.0))
    return {
        "available": True,
        "modality": "ppg",
        "backend": "scipy_fallback",
        "pulse_rate_bpm": round(float(60.0 / valid.mean()), 3),
        "pulse_amplitude_mean": round(float(np.mean(props["prominences"])), 4),
        "signal_quality": round(quality, 4),
    }


def extract_eda_features(signal: np.ndarray, sampling_hz: float) -> dict[str, Any]:
    """Decompose EDA into tonic/phasic components and SCR features (>= 10 s, >= 4 Hz)."""
    arr, reason = _check_1d_signal(signal, sampling_hz, min_hz=4.0, min_seconds=10.0, name="EDA")
    if arr is None:
        return {"available": False, "modality": "eda", "reason": reason}

    if HAS_NEUROKIT:
        import neurokit2 as nk  # type: ignore[import-not-found]
        decomposed = nk.eda_phasic(arr, sampling_rate=int(round(sampling_hz)))
        tonic = decomposed["EDA_Tonic"].to_numpy(dtype=np.float64)
        phasic = decomposed["EDA_Phasic"].to_numpy(dtype=np.float64)
        backend = "neurokit2"
    else:
        win = max(5, int(round(4.0 * sampling_hz)) | 1)
        win = min(win, len(arr) if len(arr) % 2 == 1 else len(arr) - 1)
        tonic = savgol_filter(arr, window_length=win, polyorder=2)
        phasic = arr - tonic
        backend = "scipy_fallback"

    threshold = max(0.01, 1.5 * float(phasic.std()))
    peaks, props = find_peaks(phasic, height=threshold, distance=max(1, int(round(sampling_hz))))
    return {
        "available": True,
        "modality": "eda",
        "backend": backend,
        "tonic_mean": round(float(tonic.mean()), 5),
        "tonic_std": round(float(tonic.std()), 5),
        "phasic_std": round(float(phasic.std()), 5),
        "scr_count": int(len(peaks)),
        "scr_amplitude_mean": round(float(np.mean(props["peak_heights"])), 5) if len(peaks) else 0.0,
    }


def extract_temperature_features(signal: np.ndarray, sampling_hz: float) -> dict[str, Any]:
    """Compute skin temperature summary and linear drift trend (>= 5 s, >= 1 Hz)."""
    arr, reason = _check_1d_signal(signal, sampling_hz, min_hz=1.0, min_seconds=5.0, name="Temperature")
    if arr is None:
        return {"available": False, "modality": "temperature", "reason": reason}
    t = np.arange(len(arr), dtype=np.float64) / sampling_hz
    slope = float(np.polyfit(t, arr, 1)[0])
    return {
        "available": True,
        "modality": "temperature",
        "backend": "scipy_fallback",
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
        "trend_per_second": round(slope, 6),
    }


def extract_imu_features(xyz: np.ndarray, sampling_hz: float) -> dict[str, Any]:
    """Extract motion magnitude and artifact indicators from 3-axis IMU (samples, 3)."""
    arr = np.asarray(xyz, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        return {"available": False, "modality": "imu", "reason": "IMU expects shape (samples, 3)"}
    if sampling_hz < 10.0 or len(arr) < int(np.ceil(sampling_hz * 2.0)):
        return {"available": False, "modality": "imu", "reason": "IMU requires >= 2s at >= 10 Hz"}
    if not np.isfinite(arr).all():
        return {"available": False, "modality": "imu", "reason": "IMU contains non-finite samples"}
    mag = np.linalg.norm(arr, axis=1)
    baseline = float(np.median(mag))
    deviation = np.abs(mag - baseline)
    artifact_thresh = max(0.5, 3.0 * float(np.std(deviation)))
    return {
        "available": True,
        "modality": "imu",
        "backend": "scipy_fallback",
        "magnitude_mean": round(float(mag.mean()), 5),
        "magnitude_std": round(float(mag.std()), 5),
        "magnitude_max": round(float(mag.max()), 5),
        "motion_artifact_ratio": round(float((deviation > artifact_thresh).mean()), 4),
    }


def align_and_window_multimodal(
    streams: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    window_seconds: float,
    step_seconds: float,
) -> list[dict[str, Any]]:
    """Align timestamped modality streams into synchronized windows with presence masks.

    Each stream maps modality name -> ``(timestamps_sec, values)``.
    """
    if not streams:
        return []
    if window_seconds <= 0 or step_seconds <= 0:
        raise ValueError("window_seconds and step_seconds must be positive")
    start_t = max(float(ts[0]) for ts, _ in streams.values() if len(ts))
    end_t = min(float(ts[-1]) for ts, _ in streams.values() if len(ts))
    if end_t - start_t < window_seconds:
        return []

    aligned: list[dict[str, Any]] = []
    cursor = start_t
    while cursor + window_seconds <= end_t + 1e-9:
        stop = cursor + window_seconds
        slices: dict[str, np.ndarray] = {}
        mask: dict[str, bool] = {}
        for name, (ts, vals) in streams.items():
            sel = (ts >= cursor) & (ts < stop)
            if sel.any():
                slices[name] = vals[sel]
                mask[name] = True
            else:
                mask[name] = False
        aligned.append({
            "t_start": round(cursor, 4),
            "t_end": round(stop, 4),
            "modality_mask": mask,
            "data": slices,
        })
        cursor += step_seconds
    return aligned
