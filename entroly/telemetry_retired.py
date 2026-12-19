"""Local cleanup for retired product telemetry.

Entroly no longer collects or uploads product telemetry. Earlier releases could
leave a consent record, a bounded event queue, and a pseudonymous identity under
the state directory. This module only deletes those leftover local files; it
never opens a network connection.
"""

from __future__ import annotations

import os
from pathlib import Path

RETIRED_MESSAGE = (
    "Product telemetry has been removed. Entroly collects and uploads nothing."
)

_LEGACY_FILES = (
    "telemetry.json",
    "product-telemetry.jsonl",
    "product-telemetry-markers.json",
    "product-telemetry-status.json",
    "product-telemetry-savings-remainder.json",
    "product-telemetry.lock",
)


def _state_dir() -> Path:
    configured = os.environ.get("ENTROLY_DIR", "").strip()
    return Path(configured).expanduser() if configured else Path.home() / ".entroly"


def purge_local_telemetry_state() -> list[str]:
    """Delete telemetry files left by earlier releases; return what was removed."""
    removed: list[str] = []
    base = _state_dir()
    for name in _LEGACY_FILES:
        path = base / name
        try:
            if path.is_file() or path.is_symlink():
                path.unlink()
                removed.append(name)
        except OSError:
            continue
    return removed


def status() -> dict[str, object]:
    """Static status kept for callers that previously reported telemetry."""
    return {
        "enabled": False,
        "removed": True,
        "upload_configured": False,
        "queued_events": 0,
    }
