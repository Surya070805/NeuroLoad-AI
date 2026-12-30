"""Unit tests for synthetic data, continuous adapters, preprocessing, features, and uploads."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.uploads import UploadRegistry, sanitize_filename
from ml.datasets.continuous import validate_and_load_continuous
from ml.datasets.synthetic import generate_synthetic_continuous, generate_synthetic_epochs
from ml.features.temporal import (
    compute_psd_summary,
    extract_combined_features_df,
    extract_spectral_features,
    extract_temporal_features,
    save_features_parquet,
)
from ml.preprocessing.continuous import (
    PreprocessingConfig,
    apply_channel_scaler,
    filter_signal,
    fit_channel_scaler,
    preprocess_and_window,
    score_window_quality,
)


def test_synthetic_epochs_are_deterministic_and_balanced() -> None:
    a = generate_synthetic_epochs(n_subjects=4, epochs_per_class=6, seed=7)
    b = generate_synthetic_epochs(n_subjects=4, epochs_per_class=6, seed=7)
    assert np.array_equal(a.signal, b.signal)
    assert np.array_equal(a.labels, b.labels)
    assert a.signal.shape == (48, 14, 256)
    assert a.source == "synthetic"
    assert set(np.unique(a.labels)) == {0, 1}
    assert set(np.unique(a.subjects)) == {1, 2, 3, 4}


def test_continuous_csv_and_parquet_validation(tmp_path: Path) -> None:
    samples, labels, subjects, times, ch_names = generate_synthetic_continuous(
        n_subjects=3, duration_seconds=6.0, n_channels=4, sampling_hz=128, seed=11
    )
    frame = pd.DataFrame(samples, columns=ch_names)
    frame["subject_id"] = subjects
    frame["label"] = labels
    frame["timestamp"] = times

    csv_path = tmp_path / "rec.csv"
    pq_path = tmp_path / "rec.parquet"
    frame.to_csv(csv_path, index=False)
    frame.to_parquet(pq_path, index=False)

    rec_csv = validate_and_load_continuous(csv_path)
    rec_pq = validate_and_load_continuous(pq_path)
    assert rec_csv.signals.shape == samples.shape
    assert rec_pq.signals.shape == samples.shape
    assert rec_csv.metadata["subject_count"] == 3
    assert rec_csv.metadata["sampling_hz"] == pytest.approx(128.0, abs=0.5)
    assert rec_csv.metadata["has_labels"] is True


def test_continuous_loader_rejects_bad_files(tmp_path: Path) -> None:
    bad_ext = tmp_path / "bad.pkl"
    bad_ext.write_bytes(b"not allowed")
    with pytest.raises(ValueError, match="Unsupported"):
        validate_and_load_continuous(bad_ext)

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("ch1,ch2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no rows"):
        validate_and_load_continuous(empty_csv)

    nan_csv = tmp_path / "nan.csv"
    pd.DataFrame({"ch1": [np.nan] * 20, "ch2": [1.0] * 20}).to_csv(nan_csv, index=False)
    with pytest.raises(ValueError, match="Too many missing"):
        validate_and_load_continuous(nan_csv)


def test_nyquist_validation_and_filter_modes() -> None:
    with pytest.raises(ValueError, match="Nyquist"):
        PreprocessingConfig(sampling_hz=128, bandpass_low_hz=1, bandpass_high_hz=64).validate()
    with pytest.raises(ValueError, match="Notch"):
        PreprocessingConfig(sampling_hz=100, notch_frequency_hz=60).validate()
    warnings = PreprocessingConfig(sampling_hz=128, notch_frequency_hz=60).validate()
    assert any("close to Nyquist" in w for w in warnings)

    samples, _, _, _, _ = generate_synthetic_continuous(n_subjects=1, duration_seconds=4.0, n_channels=2)
    causal, state = filter_signal(samples, PreprocessingConfig(sampling_hz=128, filter_mode="streaming"))
    offline, state2 = filter_signal(samples, PreprocessingConfig(sampling_hz=128, filter_mode="offline"))
    assert state is not None
    assert state2 is None
    assert causal.shape == offline.shape == samples.shape
    # Causal and zero-phase filters should produce meaningfully different phase trajectories.
    assert not np.allclose(causal, offline)


def test_windowing_respects_subject_boundaries_and_scaler_fit() -> None:
    samples, labels, subjects, _, ch_names = generate_synthetic_continuous(
        n_subjects=3, duration_seconds=6.0, n_channels=4, sampling_hz=128, seed=5
    )
    cfg = PreprocessingConfig(sampling_hz=128, window_seconds=2.0, overlap=0.5, notch_frequency_hz=None)
    result = preprocess_and_window(samples, cfg, labels=labels, subjects=subjects)
    assert result.windows.shape[1:] == (4, 256)
    assert result.labels is not None and result.subjects is not None
    # 6s with 2s windows and 1s step = 5 windows per subject * 3 subjects = 15.
    assert len(result.windows) == 15

    center, scale = fit_channel_scaler(result.windows[:10], mode="zscore")
    normed = apply_channel_scaler(result.windows[:10], center, scale)
    assert np.allclose(normed.mean(axis=(0, 2)), 0.0, atol=1e-5)
    assert np.allclose(normed.std(axis=(0, 2)), 1.0, atol=1e-4)

    # Constant window triggers artifact flag.
    score, flagged, details = score_window_quality(np.zeros((4, 256), dtype=np.float32), cfg)
    assert flagged is True
    assert score < 1.0
    assert len(details["flatline_channels"]) == 4

    # Feature shapes, zero-denominator safety, and Parquet round-trip.
    zero_win = np.zeros((2, 4, 256), dtype=np.float32)
    assert np.isfinite(extract_temporal_features(zero_win)).all()
    assert np.isfinite(extract_spectral_features(zero_win, 128.0)).all()
    df = extract_combined_features_df(
        result.windows, 128.0, ch_names, labels=result.labels, subjects=result.subjects,
        quality_scores=result.quality_scores,
    )
    assert df.shape[0] == 15
    assert np.isfinite(df.select_dtypes(include=[np.number]).to_numpy()).all()
    out_pq = Path("artifacts/.tmp_test_features.parquet")
    try:
        save_features_parquet(df, out_pq)
        assert pd.read_parquet(out_pq).shape == df.shape
    finally:
        out_pq.unlink(missing_ok=True)

    psd = compute_psd_summary(result.windows[0, 0], 128.0)
    assert len(psd["frequencies_hz"]) == len(psd["psd"])
    assert sum(psd["band_power_rel"].values()) == pytest.approx(1.0, abs=0.02)


def test_upload_registry_security_checks(tmp_path: Path) -> None:
    stem, suffix = sanitize_filename("../../evil name!.CSV")
    assert "/" not in stem and "\\" not in stem and ".." not in stem
    assert suffix == ".csv"
    with pytest.raises(ValueError, match="Unsupported"):
        sanitize_filename("malware.pkl")

    registry = UploadRegistry(tmp_path / "uploads", max_upload_bytes=1024 * 1024)
    samples, labels, subjects, times, ch_names = generate_synthetic_continuous(
        n_subjects=2, duration_seconds=3.0, n_channels=2, sampling_hz=64
    )
    frame = pd.DataFrame(samples, columns=ch_names)
    frame["subject_id"] = subjects
    frame["label"] = labels
    frame["timestamp"] = times
    payload = frame.to_csv(index=False).encode("utf-8")

    meta = registry.save_upload("../subj_demo.csv", payload)
    assert meta["id"].startswith("ds-")
    assert len(registry.list_datasets()) == 1
    assert registry.get_metadata(meta["id"])["rows"] == len(frame)

    tiny = UploadRegistry(tmp_path / "tiny", max_upload_bytes=16)
    with pytest.raises(ValueError, match="upload limit"):
        tiny.save_upload("small.csv", payload)
