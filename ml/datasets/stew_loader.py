"""Load the bundled MONSTER STEW export and verify its version."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path
import pickletools

import numpy as np

REVISION = "923edf62979de38b907b2c2ad684e3b734126bee"
SOURCE = "https://huggingface.co/datasets/monster-monash/STEW"
SAMPLE_RATE = 128
SIGNAL_SHAPE = (28512, 14, 256)
SUBJECT_FILE = "STEW_subject_ids.npy"
FILE_HASHES = {
    "STEW_X.npy": "623ed0b9028bee776d82c4cbae1dc0f36423f19c0425d7f1bfad82b913101ac9",
    "STEW_y.npy": "5c259097052aa7d7cc1da6f72a1428610f39f2a535bf1a492d818a9250421294",
    "STEW_metadata.npy": "216c9f14753b36955c70e41a3ce954d45e31b821d847c01641168a3a65a131f8",
    SUBJECT_FILE: "6ac944ee0c673fee678b882c9836c0cc1793ed2024ee43916bb60f62fc7f8e02",
}


@dataclass(frozen=True)
class StewEpochs:
    signal: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray


def convert_subject_ids(directory: Path) -> Path:
    """Extract the integer vector from the verified metadata without unpickling."""
    path = directory / "STEW_metadata.npy"
    if path.stat().st_size != 228481:
        raise ValueError(f"{path.name} does not match the reviewed export")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != FILE_HASHES[path.name]:
        raise ValueError(f"{path.name} does not match the reviewed export")

    # This exact NPY 1.0 file contains one little-endian int64 BINBYTES vector.
    # pickletools decodes opcodes as data and never constructs the pickle objects.
    header_end = 10 + int.from_bytes(raw[8:10], "little")
    vectors = [
        argument
        for opcode, argument, _ in pickletools.genops(raw[header_end:])
        if opcode.name == "BINBYTES"
    ]
    if len(vectors) != 1 or len(vectors[0]) != SIGNAL_SHAPE[0] * 8:
        raise ValueError("Unexpected subject ID layout in reviewed export")
    subjects = np.frombuffer(vectors[0], dtype="<i8")
    if not np.array_equal(np.unique(subjects), np.arange(1, 49)):
        raise ValueError("Unexpected subject IDs in reviewed export")

    output = directory / SUBJECT_FILE
    with output.open("xb") as destination:
        np.save(destination, subjects, allow_pickle=False)
    return output


def load_stew(directory: Path) -> StewEpochs:
    """Read verified signal and target arrays plus the converted subject IDs."""
    for name in ("STEW_X.npy", "STEW_y.npy", SUBJECT_FILE):
        with (directory / name).open("rb") as source:
            digest = file_digest(source, "sha256").hexdigest()
        if digest != FILE_HASHES[name]:
            raise ValueError(f"{name} does not match the reviewed export")

    signal = np.load(directory / "STEW_X.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(directory / "STEW_y.npy", allow_pickle=False)
    subjects = np.load(directory / SUBJECT_FILE, allow_pickle=False)
    if signal.shape != SIGNAL_SHAPE or signal.dtype != np.float32:
        raise ValueError("Unexpected STEW epoch shape or dtype")
    if labels.shape != (len(signal),) or not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Expected one binary target per epoch")
    if subjects.shape != labels.shape or subjects.dtype.kind not in "iu":
        raise ValueError("Expected one integer subject ID per epoch")
    if not np.array_equal(np.unique(subjects), np.arange(1, 49)):
        raise ValueError("Expected 48 STEW subjects with IDs from 1 to 48")
    return StewEpochs(signal, labels, subjects)
