"""Safe local storage and metadata registry for uploaded EEG recordings."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

from ml.datasets.continuous import (
    SUPPORTED_EXTENSIONS,
    ContinuousRecording,
    validate_and_load_continuous,
)

MAX_UPLOAD_BYTES_DEFAULT = 100 * 1024 * 1024
_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{3,40}$")


def sanitize_filename(filename: str) -> tuple[str, str]:
    """Return a safe basename stem and lowercased allowed extension."""
    basename = Path(filename or "").name
    if not basename or basename in (".", ".."):
        raise ValueError("Invalid filename")
    suffix = Path(basename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{suffix or 'none'}'. Allowed: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(basename).stem).strip("_")[:40] or "dataset"
    return stem, suffix


class UploadRegistry:
    """Persist validated uploaded datasets inside a dedicated directory."""

    def __init__(self, root: Path, max_upload_bytes: int = MAX_UPLOAD_BYTES_DEFAULT) -> None:
        self.root = root.resolve()
        self.max_upload_bytes = max_upload_bytes
        self.root.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root / "index.json"

    def _read_index(self) -> dict[str, dict[str, Any]]:
        if not self._index_path.is_file():
            return {}
        return json.loads(self._index_path.read_text(encoding="utf-8"))

    def _write_index(self, index: dict[str, dict[str, Any]]) -> None:
        self._index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")

    def _resolve_safe(self, dataset_id: str, suffix: str) -> Path:
        if not _ID_PATTERN.match(dataset_id):
            raise ValueError("Invalid dataset identifier")
        candidate = (self.root / f"{dataset_id}{suffix}").resolve()
        if candidate.parent != self.root:
            raise ValueError("Path traversal rejected")
        return candidate

    def save_upload(
        self,
        filename: str,
        payload: bytes,
        *,
        sampling_hz: float | None = None,
    ) -> dict[str, Any]:
        """Validate size, extension, and signal schema before registering a file."""
        if not payload:
            raise ValueError("Uploaded file is empty")
        if len(payload) > self.max_upload_bytes:
            limit_mb = self.max_upload_bytes / (1024 * 1024)
            raise ValueError(f"File exceeds configured upload limit ({limit_mb:.0f} MB)")
        stem, suffix = sanitize_filename(filename)
        dataset_id = f"ds-{uuid4().hex[:10]}"
        destination = self._resolve_safe(dataset_id, suffix)
        destination.write_bytes(payload)
        try:
            recording = validate_and_load_continuous(destination, sampling_hz=sampling_hz)
        except Exception:
            destination.unlink(missing_ok=True)
            raise

        entry = {
            "id": dataset_id,
            "name": stem,
            "source": "uploaded",
            "source_format": recording.source_format,
            "filename": f"{dataset_id}{suffix}",
            "size_bytes": len(payload),
            "uploaded_utc": datetime.now(timezone.utc).isoformat(),
            **recording.metadata,
        }
        index = self._read_index()
        index[dataset_id] = entry
        self._write_index(index)
        return entry

    def list_datasets(self) -> list[dict[str, Any]]:
        """Return metadata summaries without large preview arrays."""
        index = self._read_index()
        return [
            {k: v for k, v in item.items() if k not in ("preview", "channel_stats")}
            for item in sorted(index.values(), key=lambda x: x["uploaded_utc"], reverse=True)
        ]

    def get_metadata(self, dataset_id: str) -> dict[str, Any]:
        index = self._read_index()
        if dataset_id not in index:
            raise KeyError(f"Dataset not found: {dataset_id}")
        return index[dataset_id]

    def load_recording(self, dataset_id: str) -> ContinuousRecording:
        entry = self.get_metadata(dataset_id)
        suffix = Path(entry["filename"]).suffix.lower()
        target = self._resolve_safe(dataset_id, suffix)
        return validate_and_load_continuous(target, sampling_hz=entry["sampling_hz"])
