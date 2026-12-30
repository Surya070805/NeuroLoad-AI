"""Real CPU latency, throughput, memory, and artifact size benchmarking."""

from collections.abc import Callable
from pathlib import Path
import platform
from time import perf_counter
import tracemalloc
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from ml.models.cnn import EpochCNN
from ml.models.eegnet import EpochEEGNet
from ml.models.lstm import EpochLSTM


def _measure_callable(
    fn: Callable[[], Any],
    *,
    warmup: int = 10,
    iterations: int = 100,
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    tracemalloc.start()
    latencies_ms: list[float] = []
    for _ in range(iterations):
        t0 = perf_counter()
        fn()
        latencies_ms.append((perf_counter() - t0) * 1000.0)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "min_ms": round(float(arr.min()), 4),
        "max_ms": round(float(arr.max()), 4),
        "throughput_eps": round(1000.0 / max(mean_ms, 1e-6), 2),
        "peak_python_kb": round(peak_bytes / 1024.0, 2),
    }


def benchmark_pytorch_checkpoint(
    checkpoint_path: Path,
    arch: str,
    *,
    batch_size: int = 1,
    warmup: int = 10,
    iterations: int = 100,
    threads: int = 2,
) -> dict[str, Any]:
    """Benchmark a saved PyTorch EEG checkpoint on CPU."""
    builders = {"1d_cnn": EpochCNN, "eegnet": EpochEEGNet, "lstm": EpochLSTM}
    if arch not in builders:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose from {sorted(builders)}")
    torch.set_num_threads(threads)
    model = builders[arch]()
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
    model.eval()
    sample = torch.zeros((batch_size, 14, 256), dtype=torch.float32)

    @torch.inference_mode()
    def step() -> None:
        _ = model(sample).softmax(dim=1)

    metrics = _measure_callable(step, warmup=warmup, iterations=iterations)
    return {
        "runtime": "pytorch_cpu",
        "model": arch,
        "artifact": checkpoint_path.name,
        "size_bytes": checkpoint_path.stat().st_size,
        "batch_size": batch_size,
        "iterations": iterations,
        "threads": threads,
        **metrics,
    }


def benchmark_onnx_model(
    model_path: Path,
    *,
    label: str = "onnx_fp32",
    input_name: str = "filtered_eeg",
    output_name: str = "probabilities",
    batch_size: int = 1,
    warmup: int = 10,
    iterations: int = 100,
    threads: int = 2,
) -> dict[str, Any]:
    """Benchmark an ONNX model on ONNX Runtime CPUExecutionProvider."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    sample = np.zeros((batch_size, 14, 256), dtype=np.float32)

    def step() -> None:
        _ = session.run([output_name], {input_name: sample})

    metrics = _measure_callable(step, warmup=warmup, iterations=iterations)
    return {
        "runtime": label,
        "model": model_path.stem,
        "artifact": model_path.name,
        "size_bytes": model_path.stat().st_size,
        "batch_size": batch_size,
        "iterations": iterations,
        "threads": threads,
        **metrics,
    }


def system_info() -> dict[str, Any]:
    """Capture host CPU/OS details so benchmark results are strictly traceable."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
    }
    try:
        import psutil
        info["cpu_count_logical"] = psutil.cpu_count(logical=True)
        info["cpu_count_physical"] = psutil.cpu_count(logical=False)
        info["memory_gb"] = round(psutil.virtual_memory().total / (1024 ** 3), 2)
    except ImportError:
        pass
    return info
