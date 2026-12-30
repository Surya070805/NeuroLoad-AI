"""Train CPU neural models on the exact saved STEW baseline split."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from ml.datasets.stew_loader import FILE_HASHES, REVISION, load_stew
from ml.features.epoch_features import BANDPASS, filter_epochs
from ml.models.cnn import EpochCNN
from ml.models.eegnet import EpochEEGNet
from ml.models.epoch_model import ScaledEpochModel
from ml.models.lstm import EpochLSTM
from ml.training.validation import SEED, partition_rows
from scripts.train_baseline import metrics, write_json

MODELS = {"1d_cnn": EpochCNN, "eegnet": EpochEEGNet, "lstm": EpochLSTM}
MODEL_LABELS = {"1d_cnn": "1D-CNN", "eegnet": "EEGNet", "lstm": "LSTM"}


@torch.no_grad()
def fit_channel_scaling(model: ScaledEpochModel, epochs: torch.Tensor, rows: np.ndarray) -> None:
    """Fit population mean and scale from the given training row IDs only."""
    total = torch.zeros(14, dtype=torch.float64)
    total_squared = torch.zeros_like(total)
    for batch_rows in np.array_split(rows, max(1, (len(rows) + 255) // 256)):
        batch = epochs[batch_rows].to(torch.float64)
        total += batch.sum(dim=(0, 2))
        total_squared += batch.square().sum(dim=(0, 2))
    count = len(rows) * epochs.shape[-1]
    mean = total / count
    variance = (total_squared / count - mean.square()).clamp_min(0)
    scale = variance.sqrt()
    model.channel_mean.copy_(mean.reshape(1, 14, 1))
    model.channel_scale.copy_(torch.where(scale > 0, scale, 1.0).reshape(1, 14, 1))


def initialize(name: str, dataset: TensorDataset, rows: np.ndarray, batch_size: int):
    """Build a seeded model, optimizer, and training loader."""
    torch.manual_seed(SEED)
    model = MODELS[name]()
    fit_channel_scaling(model, dataset.tensors[0], rows)
    loader = DataLoader(
        Subset(dataset, rows.tolist()), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    return model, optimizer, loader


def train_epoch(model: ScaledEpochModel, optimizer, loader: DataLoader) -> float:
    """Train for one epoch and return the sample-weighted cross-entropy."""
    model.train()
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    for epochs, labels in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(epochs), labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(labels)
    return loss_sum / len(loader.dataset)


@torch.inference_mode()
def score(model: ScaledEpochModel, dataset: TensorDataset, rows: np.ndarray, batch_size: int):
    """Get loss, predictions and probabilities in saved row order."""
    model.eval()
    loader = DataLoader(Subset(dataset, rows.tolist()), batch_size=batch_size)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    outputs = []
    loss_sum = 0.0
    for epochs, labels in loader:
        logits = model(epochs)
        outputs.append(logits.softmax(dim=1).numpy())
        loss_sum += criterion(logits, labels).item()
    probabilities = np.concatenate(outputs)
    return loss_sum / len(rows), probabilities.argmax(axis=1), probabilities[:, 1]


def train_model(
    name: str, dataset: TensorDataset, subjects: np.ndarray, rows: dict,
    args: argparse.Namespace, output: Path,
) -> dict:
    """Select the epoch budget on validation and score a fresh development fit."""
    started = perf_counter()
    labels = dataset.tensors[1].numpy()
    model, optimizer, loader = initialize(name, dataset, rows["train"], args.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    history = []
    best_epoch = 0
    best_validation = float("-inf")
    validation_metrics = {}
    validation_rows = rows["validation"]
    for epoch in range(1, args.epochs + 1):
        training_loss = train_epoch(model, optimizer, loader)
        loss, predicted, positive = score(model, dataset, validation_rows, args.batch_size)
        current = metrics(labels[validation_rows], predicted, positive)
        balanced_accuracy = current["balanced_accuracy"]
        history.append({
            "epoch": epoch, "training_loss": training_loss, "validation_loss": loss,
            "validation_balanced_accuracy": balanced_accuracy,
        })
        print(f"{name} epoch {epoch}: validation balanced accuracy {balanced_accuracy:.4f}", flush=True)
        scheduler.step()
        if balanced_accuracy > best_validation:
            best_epoch = epoch
            best_validation = balanced_accuracy
            validation_metrics = current
        if epoch - best_epoch >= args.patience:
            break

    development = np.sort(np.concatenate((rows["train"], rows["validation"])))
    model, optimizer, loader = initialize(name, dataset, development, args.batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    for epoch in range(1, best_epoch + 1):
        train_epoch(model, optimizer, loader)
        scheduler.step()
        print(f"{name} refit epoch {epoch}/{best_epoch}", flush=True)

    test_rows = rows["test"]
    _, predicted, positive = score(model, dataset, test_rows, args.batch_size)
    labels, subjects = labels[test_rows], subjects[test_rows]
    held_out = metrics(labels, predicted, positive)
    per_subject = []
    for subject in np.unique(subjects):
        select = subjects == subject
        per_subject.append({
            "subject_id": int(subject),
            "epochs": int(select.sum()),
            "class_counts": np.bincount(labels[select], minlength=2).tolist(),
            "accuracy": float(np.mean(predicted[select] == labels[select])),
        })
    checkpoint = output / ("cnn.pt" if name == "1d_cnn" else f"{name}.pt")
    torch.save(model.state_dict(), checkpoint)
    print(f"{name}: held-out balanced accuracy {held_out['balanced_accuracy']:.4f}", flush=True)
    return {
        "validation": validation_metrics,
        "held_out": held_out,
        "held_out_per_subject": per_subject,
        "chosen_epoch": best_epoch,
        "history": history,
        "artifact_bytes": checkpoint.stat().st_size,
        "fit_and_evaluation_seconds": perf_counter() - started,
    }


def main() -> None:
    """Select an epoch budget on validation, refit, and evaluate held-out subjects."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", required=True, type=Path)
    parser.add_argument("--model", choices=MODELS, action="append",
                        help="Can be repeated. Defaults to 1d_cnn.")
    parser.add_argument("--reference-cnn-run", type=Path,
                        help="Include the existing CNN scores from the same saved split")
    parser.add_argument("--data-dir", type=Path, default=Path("data/stew"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/reports"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        parser.error("Epochs, patience, batch size and threads must be positive")

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    started = perf_counter()
    baseline = json.loads((args.baseline_run / "report.json").read_text(encoding="utf-8"))
    if baseline["dataset"]["revision"] != REVISION or baseline["dataset"]["file_sha256"] != FILE_HASHES:
        raise ValueError("Baseline report uses a different dataset export")
    split_file = args.baseline_run / "split.json"
    split_bytes = split_file.read_bytes()
    split = json.loads(split_bytes)
    selected = list(dict.fromkeys(args.model or ["1d_cnn"]))
    comparison = dict(baseline["models"])
    if args.reference_cnn_run:
        reference = json.loads((args.reference_cnn_run / "report.json").read_text(encoding="utf-8"))
        reference_split = json.loads((args.reference_cnn_run / "split.json").read_text(encoding="utf-8"))
        if (
            reference["dataset"] != baseline["dataset"]
            or reference["partitions"] != baseline["partitions"]
            or reference_split != split
        ):
            raise ValueError("Reference CNN report uses a different dataset or subject split")
        comparison["1d_cnn"] = reference["models"]["1d_cnn"]
    epochs = load_stew(args.data_dir)
    rows = partition_rows(epochs.labels, epochs.subjects, split)
    prefix = "stew-cnn" if selected == ["1d_cnn"] else "stew-neural"
    run_id = datetime.now(timezone.utc).strftime(f"{prefix}-%Y%m%dT%H%M%S%fZ")
    output = args.output_dir / run_id
    output.mkdir(parents=True)
    (output / "split.json").write_bytes(split_bytes)
    print(f"Training on saved split. Run directory: {output}", flush=True)

    filtered = np.empty(epochs.signal.shape, dtype=np.float32)
    for start in range(0, len(filtered), 256):
        end = min(start + 256, len(filtered))
        filtered[start:end] = filter_epochs(epochs.signal[start:end])
    dataset = TensorDataset(torch.from_numpy(filtered), torch.from_numpy(epochs.labels))
    feature_seconds = perf_counter() - started
    trained = {
        name: train_model(name, dataset, epochs.subjects, rows, args, output)
        for name in selected
    }
    report = {
        "dataset": baseline["dataset"],
        "partitions": baseline["partitions"],
        "baseline_run": args.baseline_run.name,
        "reference_cnn_run": args.reference_cnn_run.name if args.reference_cnn_run else None,
        "device": "cpu",
        "torch_version": str(torch.__version__),
        "settings": {
            "seed": SEED, "threads": args.threads, "batch_size": args.batch_size,
            "epoch_limit": args.epochs, "patience": args.patience,
            "bandpass_hz": BANDPASS, "causal_filter_resets_per_epoch": True,
        },
        "models": comparison | trained,
        "preparation_seconds": feature_seconds,
        "total_seconds": perf_counter() - started,
    }
    if selected == ["1d_cnn"]:
        report["history"] = trained["1d_cnn"]["history"]
        report["settings"]["chosen_epoch"] = trained["1d_cnn"]["chosen_epoch"]
    write_json(output / "report.json", report)
    lines = [
        "# STEW CPU model comparison", "",
        "All models use the same 28 training, 10 validation, and 10 held-out subjects.",
        "Each new neural model selected its epoch budget on the validation subjects, "
        "then fitted fresh on all 38 development subjects.", "",
        *[
            f"- {MODEL_LABELS[name]} selected {trained[name]['chosen_epoch']} epochs."
            for name in selected
        ],
        "",
        "| Model | Validation balanced accuracy | Held-out balanced accuracy | "
        "Held-out macro F1 | Held-out ROC AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in report["models"].items():
        val, test = result["validation"], result["held_out"]
        validation = f"{val['balanced_accuracy']:.3f}" if val is not None else "—"
        lines.append(
            f"| {MODEL_LABELS.get(name, name)} | {validation} | {test['balanced_accuracy']:.3f} | "
            f"{test['macro_f1']:.3f} | {test['roc_auc']:.3f} |"
        )
    lines.extend([
        "", "See [report.json](report.json) for loss curves and per-subject results, "
        "and [split.json](split.json) for the original subject partitions.",
    ])
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Comparison report: {output / 'README.md'}", flush=True)


if __name__ == "__main__":
    main()
