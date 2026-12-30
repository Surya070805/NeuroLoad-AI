"""Benchmark PyTorch CPU, ONNX FP32, and optional dynamic INT8 ONNX models."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from ml.deployment.benchmark import (
    benchmark_onnx_model,
    benchmark_pytorch_checkpoint,
    system_info,
)
from ml.deployment.quantization import quantize_onnx_dynamic
from scripts.train_baseline import write_json


def run_benchmark(
    run_directory: Path,
    *,
    output_dir: Path = Path("artifacts/benchmarks"),
    batch_size: int = 1,
    iterations: int = 100,
    warmup: int = 10,
    quantize: bool = True,
) -> dict:
    """Run real CPU benchmarks on a CNN run directory and save report artifacts."""
    cnn_pt = run_directory / "cnn.pt"
    cnn_onnx = run_directory / "cnn.onnx"
    if not cnn_pt.is_file():
        raise FileNotFoundError(f"Expected checkpoint not found: {cnn_pt}")

    results = [
        benchmark_pytorch_checkpoint(
            cnn_pt, "1d_cnn", batch_size=batch_size, warmup=warmup, iterations=iterations
        )
    ]

    quantization_summary = None
    if cnn_onnx.is_file():
        results.append(
            benchmark_onnx_model(
                cnn_onnx, label="onnx_fp32", batch_size=batch_size, warmup=warmup, iterations=iterations
            )
        )
        if quantize:
            quant_dir = output_dir / "quantized"
            quant_path = quant_dir / f"{run_directory.name}-cnn-int8.onnx"
            try:
                sample = np.random.default_rng(42).normal(0, 1, size=(16, 14, 256)).astype(np.float32)
                quantization_summary = quantize_onnx_dynamic(
                    cnn_onnx, quant_path, sample_batch=sample
                )
                results.append(
                    benchmark_onnx_model(
                        quant_path, label="onnx_int8_dynamic",
                        batch_size=batch_size, warmup=warmup, iterations=iterations,
                    )
                )
            except Exception as error:
                quantization_summary = {"status": "unavailable", "reason": str(error)}

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    payload = {
        "benchmark_id": f"bench-{timestamp}",
        "run": run_directory.name,
        "created_utc": timestamp,
        "system": system_info(),
        "batch_size": batch_size,
        "warmup": warmup,
        "iterations": iterations,
        "results": results,
        "quantization": quantization_summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / f"bench-{timestamp}.json"
    write_json(report_path, payload)

    md_lines = [
        "# NeuroLoad AI — CPU Inference Benchmark", "",
        f"- Run: `{run_directory.name}`",
        f"- Host: `{payload['system']['platform']}` ({payload['system'].get('processor', 'CPU')})",
        f"- Batch size: `{batch_size}`, warmup: `{warmup}`, iterations: `{iterations}`", "",
        "| Runtime | Artifact | Size (KB) | Mean (ms) | p50 (ms) | p95 (ms) | Throughput (ep/s) | Peak Python (KB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        md_lines.append(
            f"| {row['runtime']} | `{row['artifact']}` | {row['size_bytes']/1024:.1f} | "
            f"{row['mean_ms']:.3f} | {row['p50_ms']:.3f} | {row['p95_ms']:.3f} | "
            f"{row['throughput_eps']:.1f} | {row['peak_python_kb']:.1f} |"
        )
    if quantization_summary and "size_reduction_pct" in quantization_summary:
        md_lines.extend([
            "", "## Dynamic INT8 Quantization",
            f"- Size reduction: {quantization_summary['size_reduction_pct']:.2f}% "
            f"({quantization_summary['input_bytes']} -> {quantization_summary['quantized_bytes']} bytes)",
            f"- Max abs probability diff (n={quantization_summary.get('parity_samples', 0)}): "
            f"{quantization_summary.get('max_abs_probability_diff', 'n/a')}",
            f"- Class disagreements: {quantization_summary.get('class_disagreements', 'n/a')}",
        ])
    md_lines.extend([
        "", "> Note: Benchmarks apply only to this tested host. No performance is claimed for "
        "untested edge hardware (Raspberry Pi, Jetson, Intel NUC).",
    ])
    (output_dir / f"bench-{timestamp}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    payload["report_path"] = str(report_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="CNN run directory containing cnn.pt")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/benchmarks"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--no-quantize", action="store_true")
    args = parser.parse_args()
    result = run_benchmark(
        args.run, output_dir=args.output_dir, batch_size=args.batch_size,
        iterations=args.iterations, warmup=args.warmup, quantize=not args.no_quantize,
    )
    print(json.dumps(result["results"], indent=2))
    print(f"Saved report: {result['report_path']}")


if __name__ == "__main__":
    main()
