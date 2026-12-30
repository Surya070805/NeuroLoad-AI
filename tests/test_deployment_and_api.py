"""Integration tests for new API endpoints and CPU deployment benchmarks."""

import os
from pathlib import Path
import time

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from backend.app.main import create_app
from ml.datasets.synthetic import generate_synthetic_continuous
from ml.deployment.benchmark import benchmark_onnx_model, benchmark_pytorch_checkpoint
from ml.deployment.quantization import quantize_onnx_dynamic

CNN_RUN = os.environ.get("NEUROLOAD_TEST_RUN")


@pytest.mark.skipif(not CNN_RUN, reason="Set NEUROLOAD_TEST_RUN to run API integration tests")
def test_new_api_endpoints_and_background_training(tmp_path: Path) -> None:
    run_dir = Path(CNN_RUN)
    app = create_app(
        Path("data/stew"),
        run_dir,
        uploads_directory=tmp_path / "uploads",
        benchmarks_directory=tmp_path / "benchmarks",
    )
    with TestClient(app) as client:
        # Datasets listing includes built-in STEW.
        ds = client.get("/api/datasets").json()["datasets"]
        assert ds[0]["id"] == "stew-sample"
        assert client.get("/api/datasets/stew-sample").status_code == 200

        # Signal explorer returns causal and offline comparisons + PSD.
        subjects = client.get("/api/overview").json()["held_out_subjects"]
        sid = subjects[0]["id"]
        exp = client.get(f"/api/signal/explore?subject={sid}&offset=0&channel=0&filter_mode=streaming")
        assert exp.status_code == 200
        body = exp.json()
        assert len(body["raw"]) == 256 and len(body["filtered"]) == 256
        assert "psd_filtered" in body and 0.0 <= body["quality_score"] <= 1.0

        # Upload continuous CSV and test preprocessing endpoint.
        samples, labels, subjs, times, ch_names = generate_synthetic_continuous(
            n_subjects=4, duration_seconds=6.0, n_channels=3, sampling_hz=128
        )
        frame = pd.DataFrame(samples, columns=ch_names)
        frame["subject_id"] = subjs
        frame["label"] = labels
        frame["timestamp"] = times
        upload = client.post(
            "/api/datasets/upload",
            files={"file": ("demo.csv", frame.to_csv(index=False).encode("utf-8"), "text/csv")},
            data={"sampling_hz": "128"},
        )
        assert upload.status_code == 200, upload.text
        up_id = upload.json()["id"]

        prep = client.post("/api/preprocessing/run", json={
            "dataset_id": up_id, "bandpass_low_hz": 1.0, "bandpass_high_hz": 45.0,
            "notch_frequency_hz": 50.0, "window_seconds": 2.0, "overlap": 0.5,
        })
        assert prep.status_code == 200
        assert prep.json()["window_count"] > 0

        # Invalid Nyquist cutoff must be rejected cleanly with HTTP 400.
        bad_prep = client.post("/api/preprocessing/run", json={
            "dataset_id": up_id, "bandpass_low_hz": 1.0, "bandpass_high_hz": 80.0,
        })
        assert bad_prep.status_code == 400

        # Background training job completes on uploaded continuous recording.
        job_resp = client.post("/api/training/start", json={
            "model_name": "logistic_regression", "dataset_id": up_id,
        })
        assert job_resp.status_code == 200
        job_id = job_resp.json()["job_id"]
        deadline = time.time() + 15.0
        status = {}
        while time.time() < deadline:
            status = client.get(f"/api/training/{job_id}/status").json()
            if status["status"] in ("completed", "failed"):
                break
            time.sleep(0.15)
        assert status.get("status") == "completed", status
        assert 0.0 <= status["metrics"]["balanced_accuracy"] <= 1.0

        # Deployment artifacts listing and CPU benchmark.
        artifacts = client.get("/api/deployment/artifacts")
        assert artifacts.status_code == 200
        assert any(a["name"] == "cnn.pt" for a in artifacts.json()["artifacts"])

        bench = client.post("/api/deployment/benchmark", json={"iterations": 15, "quantize": False})
        assert bench.status_code == 200
        assert len(bench.json()["results"]) >= 1

        # Models, bootstrap CI statistics, and optional multimodal status endpoints.
        models = client.get("/api/models")
        assert models.status_code == 200
        assert len(models.json()["models"]) >= 1

        stats = client.get("/api/evaluation/statistics")
        assert stats.status_code == 200
        assert stats.json()["method"] == "subject_level_percentile_bootstrap"
        assert "1d_cnn" in stats.json()["held_out_subject_accuracy_ci"]

        mm = client.get("/api/multimodal/status")
        assert mm.status_code == 200
        assert "EarlyFusionNet" in mm.json()["fusion_architectures"]


@pytest.mark.skipif(not CNN_RUN, reason="Set NEUROLOAD_TEST_RUN to run benchmark unit checks")
def test_benchmark_and_optional_quantization(tmp_path: Path) -> None:
    run_dir = Path(CNN_RUN)
    pt = benchmark_pytorch_checkpoint(run_dir / "cnn.pt", "1d_cnn", warmup=2, iterations=10)
    assert pt["mean_ms"] > 0 and pt["size_bytes"] > 0

    onnx_path = run_dir / "cnn.onnx"
    if onnx_path.is_file():
        ox = benchmark_onnx_model(onnx_path, warmup=2, iterations=10)
        assert ox["mean_ms"] > 0 and ox["size_bytes"] > 0
        quant_out = tmp_path / "cnn-int8.onnx"
        res = quantize_onnx_dynamic(onnx_path, quant_out)
        assert quant_out.is_file() and res["quantized_bytes"] > 0
