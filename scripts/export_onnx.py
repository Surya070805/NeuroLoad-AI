"""Export the trained CNN and verify ONNX Runtime on every held-out epoch."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from ml.datasets.stew_loader import FILE_HASHES, REVISION, load_stew
from ml.features.epoch_features import BANDPASS, filter_epochs
from ml.models.cnn import EpochCNN, load_checkpoint
from ml.training.validation import partition_rows
from scripts.train_baseline import write_json

ATOL = 1e-4
OPSET = 18
INPUT = "filtered_eeg"
OUTPUT = "probabilities"


class CNNProbabilities(nn.Module):
    """Expose the probabilities consumed by recorded replay."""

    def __init__(self, model: EpochCNN) -> None:
        super().__init__()
        self.model = model

    def forward(self, epochs: torch.Tensor) -> torch.Tensor:
        return self.model(epochs).softmax(dim=1)


@torch.inference_mode()
def compare(model: CNNProbabilities, session, epochs: np.ndarray) -> tuple[float, int]:
    """Return the maximum probability error and class disagreements for one batch."""
    pytorch = model(torch.from_numpy(epochs)).numpy()
    exported = session.run([OUTPUT], {INPUT: epochs})[0]
    if exported.shape != pytorch.shape or not np.isfinite(exported).all():
        raise ValueError("Invalid ONNX probability output")
    diff = float(np.max(np.abs(pytorch - exported)))
    disagreements = int(np.sum(pytorch.argmax(axis=1) != exported.argmax(axis=1)))
    return diff, disagreements


def main() -> None:
    """Validate a dynamic-batch ONNX graph and publish it after parity passes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=Path("data/stew"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = json.loads((args.run / "report.json").read_text(encoding="utf-8"))
    dataset = report["dataset"]
    if dataset["revision"] != REVISION or dataset["file_sha256"] != FILE_HASHES:
        raise ValueError("CNN report does not match this STEW export")
    split = json.loads((args.run / "split.json").read_text(encoding="utf-8"))
    epochs = load_stew(args.data_dir)
    test = partition_rows(epochs.labels, epochs.subjects, split)["test"]
    model = CNNProbabilities(load_checkpoint(args.run / "cnn.pt")).eval()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1

    with TemporaryDirectory(prefix=".export-", dir=args.run) as scratch:
        temporary = Path(scratch) / "cnn.onnx"
        torch.onnx.export(
            model, (torch.zeros((2, 14, 256), dtype=torch.float32),), temporary,
            input_names=[INPUT], output_names=[OUTPUT], opset_version=OPSET,
            dynamo=True, external_data=False,
            dynamic_shapes=({0: torch.export.Dim("batch")},), verbose=False,
        )
        onnx.checker.check_model(str(temporary), full_check=True)
        session = ort.InferenceSession(
            str(temporary), sess_options=options, providers=["CPUExecutionProvider"]
        )
        first_epoch = filter_epochs(epochs.signal[test[:1]]).astype(np.float32)
        single_diff, single_disagreements = compare(model, session, first_epoch)
        max_diff = 0.0
        disagreements = 0
        for start in range(0, len(test), 128):
            filtered = filter_epochs(epochs.signal[test[start:start + 128]]).astype(np.float32)
            diff, errors = compare(model, session, filtered)
            max_diff = max(max_diff, diff)
            disagreements += errors
        del session
        if max(max_diff, single_diff) > ATOL or disagreements or single_disagreements:
            raise ValueError(f"ONNX parity failed: max error {max_diff}, {disagreements} disagreements")
        output = args.run / "cnn.onnx"
        temporary.replace(output)

    parity = {
        "opset": OPSET,
        "execution_provider": "CPUExecutionProvider",
        "onnx_version": onnx.__version__,
        "runtime_version": ort.__version__,
        "input": {"name": INPUT, "shape": ["batch", 14, 256], "dtype": "float32"},
        "external_preprocessing": {"bandpass_hz": BANDPASS, "reset_per_epoch": True},
        "output": {"name": OUTPUT, "classes": [0, 1]},
        "held_out_subjects": len(split["test"]),
        "held_out_epochs": len(test),
        "absolute_tolerance": ATOL,
        "maximum_absolute_probability_error": max_diff,
        "class_disagreements": disagreements,
        "single_epoch_maximum_absolute_error": single_diff,
        "single_epoch_class_disagreements": single_disagreements,
        "model_bytes": output.stat().st_size,
    }
    write_json(args.run / "onnx_parity.json", parity)
    print(f"ONNX parity passed on {len(test):,} held-out epochs. Max difference {max_diff:.3g}.")
    print(output)


if __name__ == "__main__":
    main()
