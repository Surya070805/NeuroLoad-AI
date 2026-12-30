"""Optional dynamic INT8 quantization and parity verification for ONNX models."""

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort


def quantize_onnx_dynamic(
    input_path: Path,
    output_path: Path,
    *,
    sample_batch: np.ndarray | None = None,
    input_name: str = "filtered_eeg",
    output_name: str = "probabilities",
) -> dict[str, Any]:
    """Quantize an FP32 ONNX model dynamically to INT8 and measure parity."""
    from tempfile import TemporaryDirectory

    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-not-found]

    if not input_path.is_file():
        raise FileNotFoundError(f"ONNX model not found: {input_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Strip stale intermediate value_info emitted by dynamo exporters so ORT quantization succeeds.
    with TemporaryDirectory(prefix="neuroload-quant-") as scratch:
        cleaned_input = Path(scratch) / "model_clean.onnx"
        model_proto = onnx.load(str(input_path))
        del model_proto.graph.value_info[:]
        onnx.save(model_proto, str(cleaned_input))
        quantize_dynamic(
            model_input=str(cleaned_input),
            model_output=str(output_path),
            weight_type=QuantType.QInt8,
            extra_options={"DisableShapeInference": True},
        )

    result: dict[str, Any] = {
        "input_model": str(input_path),
        "quantized_model": str(output_path),
        "input_bytes": input_path.stat().st_size,
        "quantized_bytes": output_path.stat().st_size,
        "size_reduction_pct": round(
            100.0 * (1.0 - output_path.stat().st_size / max(1, input_path.stat().st_size)),
            2,
        ),
        "quantization_type": "dynamic_int8",
    }

    if sample_batch is not None:
        batch = np.asarray(sample_batch, dtype=np.float32)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        fp32_sess = ort.InferenceSession(str(input_path), sess_options=options, providers=["CPUExecutionProvider"])
        int8_sess = ort.InferenceSession(str(output_path), sess_options=options, providers=["CPUExecutionProvider"])
        fp32_out = fp32_sess.run([output_name], {input_name: batch})[0]
        int8_out = int8_sess.run([output_name], {input_name: batch})[0]
        max_diff = float(np.max(np.abs(fp32_out - int8_out)))
        disagreements = int(np.sum(fp32_out.argmax(axis=1) != int8_out.argmax(axis=1)))
        result.update({
            "parity_samples": int(len(batch)),
            "max_abs_probability_diff": round(max_diff, 8),
            "class_disagreements": disagreements,
        })
    return result
