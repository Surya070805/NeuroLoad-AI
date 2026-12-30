"""Optional Lab Streaming Layer (LSL) adapter for live compatible EEG hardware.

The rest of NeuroLoad AI operates fully offline without ``pylsl`` or physical
EEG hardware. This adapter surfaces clear availability status when missing.
"""

from importlib.util import find_spec
from typing import Any

HAS_PYLSL = bool(find_spec("pylsl"))


def lsl_status() -> dict[str, Any]:
    """Return whether optional LSL hardware streaming is available on this host."""
    return {
        "available": HAS_PYLSL,
        "package": "pylsl",
        "message": (
            "LSL runtime detected; call discover_lsl_streams() to list live EEG inlets."
            if HAS_PYLSL
            else "Optional dependency 'pylsl' is not installed. Hardware streaming is disabled."
        ),
    }


def discover_lsl_streams(stream_type: str = "EEG", timeout: float = 2.0) -> list[dict[str, Any]]:
    """Resolve live LSL streams of the requested type, returning empty if unavailable."""
    if not HAS_PYLSL:
        return []
    import pylsl  # type: ignore[import-not-found]
    infos = pylsl.resolve_byprop("type", stream_type, timeout=timeout)
    return [
        {
            "name": info.name(),
            "type": info.type(),
            "channel_count": info.channel_count(),
            "nominal_srate": info.nominal_srate(),
            "source_id": info.source_id(),
        }
        for info in infos
    ]


class LSLStreamReader:
    """Thin pull-chunk wrapper around a resolved pylsl StreamInlet."""

    def __init__(self, stream_name: str | None = None, *, stream_type: str = "EEG", timeout: float = 5.0) -> None:
        if not HAS_PYLSL:
            raise RuntimeError("Optional dependency 'pylsl' is not installed.")
        import pylsl  # type: ignore[import-not-found]
        if stream_name:
            streams = pylsl.resolve_byprop("name", stream_name, timeout=timeout)
        else:
            streams = pylsl.resolve_byprop("type", stream_type, timeout=timeout)
        if not streams:
            raise RuntimeError(f"No matching LSL stream found (name={stream_name!r}, type={stream_type!r})")
        self._inlet = pylsl.StreamInlet(streams[0])
        self.info = streams[0]

    def pull_chunk(self, max_samples: int = 256) -> tuple[list[list[float]], list[float]]:
        """Pull available samples and timestamps without blocking indefinitely."""
        return self._inlet.pull_chunk(timeout=0.0, max_samples=max_samples)
