"""Safe artifact discovery, ONNX export, and CPU benchmark helpers for the API."""

import json
from datetime import UTC
from pathlib import Path
from typing import Any

import numpy as np

from ml.deployment.benchmark import (
    benchmark_onnx_model,
    benchmark_pytorch_checkpoint,
    system_info,
)
from ml.deployment.quantization import quantize_onnx_dynamic
from ml.models.cnn import load_checkpoint as load_cnn
from scripts.export_onnx import INPUT, OPSET, OUTPUT, CNNProbabilities
from scripts.train_baseline import write_json


def list_model_artifacts(reports_root: Path, benchmarks_root: Path) -> dict[str, Any]:
    """Enumerate real saved model artifacts and completed benchmark reports."""
    artifacts: list[dict[str, Any]] = []
    if reports_root.is_dir():
        for run_dir in sorted(reports_root.iterdir(), reverse=True):
            if not run_dir.is_dir():
                continue
            for file_path in sorted(run_dir.iterdir()):
                if file_path.suffix.lower() in (".pt", ".onnx", ".joblib"):
                    kind = (
                        "onnx" if file_path.suffix.lower() == ".onnx"
                        else "pytorch" if file_path.suffix.lower() == ".pt"
                        else "sklearn"
                    )
                    artifacts.append({
                        "run": run_dir.name,
                        "name": file_path.name,
                        "kind": kind,
                        "size_bytes": file_path.stat().st_size,
                        "size_kb": round(file_path.stat().st_size / 1024.0, 2),
                    })
    benchmarks: list[dict[str, Any]] = []
    if benchmarks_root.is_dir():
        for path in sorted(benchmarks_root.glob("bench-*.json"), reverse=True)[:10]:
            try:
                benchmarks.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
    return {"system": system_info(), "artifacts": artifacts, "benchmarks": benchmarks}


def run_api_benchmark(
    run_directory: Path,
    benchmarks_root: Path,
    *,
    iterations: int = 40,
    quantize: bool = True,
) -> dict[str, Any]:
    """Benchmark the active CNN run's PyTorch, ONNX FP32, and optional INT8 artifacts."""
    cnn_pt = run_directory / "cnn.pt"
    if not cnn_pt.is_file():
        raise FileNotFoundError("Active run does not contain cnn.pt")
    results = [
        benchmark_pytorch_checkpoint(cnn_pt, "1d_cnn", warmup=5, iterations=iterations)
    ]
    cnn_onnx = run_directory / "cnn.onnx"
    quantization = None
    if cnn_onnx.is_file():
        results.append(
            benchmark_onnx_model(cnn_onnx, label="onnx_fp32", warmup=5, iterations=iterations)
        )
        if quantize:
            quant_path = benchmarks_root / "quantized" / f"{run_directory.name}-cnn-int8.onnx"
            try:
                sample = np.random.default_rng(42).normal(0, 1, size=(16, 14, 256)).astype(np.float32)
                quantization = quantize_onnx_dynamic(cnn_onnx, quant_path, sample_batch=sample)
                results.append(
                    benchmark_onnx_model(
                        quant_path, label="onnx_int8_dynamic", warmup=5, iterations=iterations
                    )
                )
            except Exception as error:
                quantization = {"status": "unavailable", "reason": str(error)}

    from datetime import datetime
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    payload = {
        "benchmark_id": f"bench-{ts}",
        "run": run_directory.name,
        "created_utc": ts,
        "system": system_info(),
        "batch_size": 1,
        "iterations": iterations,
        "results": results,
        "quantization": quantization,
    }
    benchmarks_root.mkdir(parents=True, exist_ok=True)
    write_json(benchmarks_root / f"bench-{ts}.json", payload)
    return payload


def export_active_cnn_onnx(run_directory: Path) -> dict[str, Any]:
    """Export the active run's cnn.pt to cnn.onnx with dynamic batch validation."""
    import onnx
    import torch

    cnn_pt = run_directory / "cnn.pt"
    if not cnn_pt.is_file():
        raise FileNotFoundError("Active run does not contain cnn.pt")
    out_path = run_directory / "cnn.onnx"
    if not out_path.is_file():
        model = CNNProbabilities(load_cnn(cnn_pt)).eval()
        torch.onnx.export(
            model,
            (torch.zeros((2, 14, 256), dtype=torch.float32),),
            out_path,
            input_names=[INPUT],
            output_names=[OUTPUT],
            opset_version=OPSET,
            dynamo=True,
            external_data=False,
            dynamic_shapes=({0: torch.export.Dim("batch")},),
            verbose=False,
        )
        onnx.checker.check_model(str(out_path), full_check=True)
    parity_path = run_directory / "onnx_parity.json"
    parity = json.loads(parity_path.read_text(encoding="utf-8")) if parity_path.is_file() else None
    return {
        "run": run_directory.name,
        "artifact": out_path.name,
        "size_bytes": out_path.stat().st_size,
        "opset": OPSET,
        "parity": parity,
    }
