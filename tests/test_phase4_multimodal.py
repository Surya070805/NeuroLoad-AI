"""Unit and synthetic integration tests for Phase 4 multimodal & LSL modules."""

import numpy as np
import pytest
import torch

from ml.features.physiological import (
    align_and_window_multimodal,
    available_physiological_backends,
    extract_ecg_features,
    extract_eda_features,
    extract_imu_features,
    extract_ppg_features,
    extract_temperature_features,
)
from ml.inference.lsl_adapter import discover_lsl_streams, lsl_status
from ml.models.fusion import AttentionFusionNet, EarlyFusionNet, LateFusionNet


def _synthetic_pulse_train(fs: float, duration_s: float, bpm: float) -> np.ndarray:
    t = np.arange(int(fs * duration_s)) / fs
    period = 60.0 / bpm
    sig = np.zeros_like(t)
    for beat_t in np.arange(0.5, duration_s - 0.5, period):
        sig += np.exp(-0.5 * ((t - beat_t) / 0.02) ** 2)
    return sig + 0.02 * np.random.default_rng(42).normal(size=len(t))


def test_physiological_extractors_and_gating() -> None:
    backends = available_physiological_backends()
    assert "ecg" in backends["modalities"]

    # ECG: valid synthetic pulse train + short-signal rejection.
    ecg = _synthetic_pulse_train(100.0, 15.0, 72.0)
    ecg_res = extract_ecg_features(ecg, 100.0)
    assert ecg_res["available"] is True
    assert 60.0 <= ecg_res["heart_rate_bpm"] <= 85.0
    assert extract_ecg_features(ecg[:200], 100.0)["available"] is False
    assert extract_ecg_features(np.zeros(2000), 100.0)["available"] is False

    # PPG: valid synthetic sinusoidal pulse.
    t_ppg = np.arange(10 * 50) / 50.0
    ppg = np.sin(2 * np.pi * 1.2 * t_ppg)
    ppg_res = extract_ppg_features(ppg, 50.0)
    assert ppg_res["available"] is True
    assert 65.0 <= ppg_res["pulse_rate_bpm"] <= 80.0
    assert extract_ppg_features(ppg[:50], 50.0)["available"] is False

    # EDA: tonic drift + synthetic SCR peaks.
    t_eda = np.arange(20 * 8) / 8.0
    eda = 2.0 + 0.01 * t_eda + 0.4 * np.exp(-0.5 * ((t_eda - 6.0) / 0.6) ** 2) + 0.5 * np.exp(-0.5 * ((t_eda - 14.0) / 0.6) ** 2)
    eda_res = extract_eda_features(eda, 8.0)
    assert eda_res["available"] is True
    assert eda_res["scr_count"] >= 2
    assert extract_eda_features(eda[:20], 8.0)["available"] is False

    # Temperature: linear warming trend.
    t_temp = np.arange(10 * 2) / 2.0
    temp = 33.0 + 0.05 * t_temp
    temp_res = extract_temperature_features(temp, 2.0)
    assert temp_res["available"] is True
    assert temp_res["trend_per_second"] == pytest.approx(0.05, abs=0.005)

    # IMU: steady gravity + one motion burst.
    imu = np.tile([0.0, 0.0, 9.81], (100, 1))
    imu[50:53, 0] = 5.0
    imu_res = extract_imu_features(imu, 20.0)
    assert imu_res["available"] is True
    assert imu_res["motion_artifact_ratio"] > 0.0
    assert extract_imu_features(np.zeros((100, 2)), 20.0)["available"] is False


def test_multimodal_timestamp_alignment() -> None:
    eeg_ts = np.arange(0, 10, 1 / 128)
    eda_ts = np.arange(0, 10, 1 / 4)
    windows = align_and_window_multimodal(
        {
            "eeg": (eeg_ts, np.zeros((len(eeg_ts), 2))),
            "eda": (eda_ts, np.ones(len(eda_ts))),
        },
        window_seconds=2.0,
        step_seconds=1.0,
    )
    assert len(windows) >= 7
    assert all(w["modality_mask"]["eeg"] and w["modality_mask"]["eda"] for w in windows)


def test_fusion_architectures_with_missing_modality_masks() -> None:
    dims = {"eeg": 16, "ecg": 4, "eda": 5}
    batch = 6
    inputs = {name: torch.randn(batch, dim) for name, dim in dims.items()}
    # Mix full modalities, missing ECG/EDA, and single-modality rows.
    mask = torch.tensor([
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 0],
        [1, 0, 0],
        [0, 1, 1],
        [1, 1, 1],
    ], dtype=torch.float32)
    labels = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)

    for cls in (EarlyFusionNet, LateFusionNet, AttentionFusionNet):
        model = cls(dims)
        logits = model(inputs, mask)
        assert logits.shape == (batch, 2)
        assert torch.isfinite(logits).all()
        loss = torch.nn.functional.cross_entropy(logits, labels)
        loss.backward()
        assert torch.isfinite(loss)


def test_lsl_adapter_graceful_when_unavailable() -> None:
    status = lsl_status()
    assert isinstance(status["available"], bool)
    if not status["available"]:
        assert discover_lsl_streams() == []
