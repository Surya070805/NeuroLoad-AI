# Deployment & Edge Benchmarking Guide

## Local Development (Windows & Linux)

### 1. Export PyTorch 1D-CNN to ONNX with Parity Check

```bash
python -m scripts.export_onnx --run artifacts/reports/<stew-cnn-run>
```

Verified ONNX Runtime parity on all 5,940 held-out epochs (`opset 18`, `CPUExecutionProvider`):
- Artifact size: `85,991 bytes` (`84.0 KB`)
- Max probability error vs. PyTorch: `1.22e-6`
- Class disagreements: `0`

### 2. Run CPU Benchmark & Optional Dynamic INT8 Quantization

```bash
python -m scripts.benchmark --run artifacts/reports/<stew-cnn-run> --iterations 100
```

Outputs timestamped JSON and Markdown reports under `artifacts/benchmarks/`. Measured on this Windows 11 Intel CPU host (`batch_size=1`, `iterations=100`, `threads=2`, [bench-20261229T145639789296Z.md](../artifacts/benchmarks/bench-20261229T145639789296Z.md)):

| Runtime | Size (KB) | Mean (ms) | p50 (ms) | Throughput (ep/s) |
|---|---:|---:|---:|---:|
| PyTorch CPU (`cnn.pt`) | 71.2 | 4.929 | 4.259 | 202.9 |
| ONNX FP32 (`cnn.onnx`) | 84.0 | **0.386** | **0.317** | **2,590.0** |
| ONNX INT8 dynamic | **32.9** (-60.9%) | 2.063 | 1.707 | 484.7 |

Dynamic INT8 quantization matched FP32 class predictions (`0` disagreements, max abs diff `4.011e-05`, `n=16`). On this x86 CPU, INT8 cuts disk size by 60.9% but runs slower than FP32 due to dynamic quantization overhead on `Conv1d` operators.

### 3. Docker Compose Deployment

```bash
docker compose config
RUN_DIR=artifacts/reports/stew-cnn-20261229T131059962311Z docker compose up --build
```

In PowerShell, set `$env:RUN_DIR = 'artifacts/reports/stew-cnn-20261229T131059962311Z'` before running `docker compose up --build`. Substitute your CNN run directory as needed. Compose forwards the project-relative path to the backend. The backend uses Python 3.13 and writes uploads to the mounted artifacts directory.

Open the dashboard at `http://127.0.0.1:5173`. Nginx serves the frontend and forwards `/api/` and `/ws/` to the backend on the same origin. The direct backend port is available at `http://127.0.0.1:8000`. Both published ports bind to loopback.

## Edge Hardware Targets

No performance figures are claimed for hardware that has not been directly benchmarked.

| Target | Recommended Runtime | Notes | Status |
|---|---|---|---|
| **Desktop / Laptop (CPU)** | PyTorch CPU or ONNX Runtime (`CPUExecutionProvider`) | Primary development and verified host target | Tested (Windows 11, Python 3.13.5) |
| **Raspberry Pi 4 / 5 (ARM64)** | `onnxruntime` ARM64 wheel + `cnn.onnx` | Avoid full PyTorch/SHAP installs on edge; run causal `filter_epochs` in NumPy/SciPy | Documented (untested) |
| **NVIDIA Jetson Orin / Nano** | `onnxruntime-gpu` or optional TensorRT EP | Verify TensorRT opset support against `cnn.onnx` before deployment | Documented (untested) |
| **Intel NUC (x86_64)** | ONNX Runtime CPU (optionally OpenVINO EP) | Tune `intra_op_num_threads` to physical core count | Documented (untested) |

## Security Notes for Public Hosting

- Require authentication and TLS before exposing API endpoints outside localhost.
- Keep `CORS_ORIGINS` tightly restricted and leave `MAX_UPLOAD_SIZE_MB` bounded.
- Never load untrusted `.joblib` or `.pt` files uploaded from external users.
