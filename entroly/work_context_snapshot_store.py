"""Retired context snapshot storage; explicit native byte verification remains."""

from __future__ import annotations

import copy
import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

from .work_graph_store import WorkGraphStore, WorkGraphStateError

CONTEXT_SNAPSHOT_TOKEN_PREFIX = "wctx1."
DEFAULT_MAX_CONTEXT_BYTES = 512 * 1024
DEFAULT_MAX_SNAPSHOTS = 8_192
DEFAULT_MAX_TOTAL_BYTES = 256 * 1024 * 1024
_HEX = frozenset("0123456789abcdef")
_VOLATILE_CONTEXT_FIELDS = frozenset({"generation", "command"})


class WorkContextSnapshotError(WorkGraphStateError):
    """A context snapshot is malformed, unsafe, missing, or exceeds bounds."""


def _verify_snapshot_bytes(raw: bytes, expected_digest: str) -> None:
    """Delegate v1 snapshot commitment semantics to the Rust kernel."""
    try:
        from entroly_core import verified_context_snapshot_verify_bytes
    except (ImportError, AttributeError) as exc:
        raise WorkContextSnapshotError(
            "native context snapshot verifier is unavailable"
        ) from exc
    try:
        actual = verified_context_snapshot_verify_bytes(raw, expected_digest)
    except (TypeError, ValueError) as exc:
        raise WorkContextSnapshotError(str(exc)) from exc
    if actual != expected_digest:
        raise WorkContextSnapshotError(
            "native context snapshot verifier returned a different commitment"
        )


class WorkContextSnapshotStore:
    """Repository-scoped exact context bytes keyed by verified context identity."""

    def __init__(self, *args: Any, **kwargs: Any):
        pass

    @staticmethod
    def _valid_digest(value: object) -> bool:
        return (
            isinstance(value, str)
            and len(value) == 64
            and all(ch in _HEX for ch in value)
        )

    @classmethod
    def token_for_commitment(cls, commitment: str) -> str:
        """Derive the durable short locator carried by MCP/continuation state."""
        if not cls._valid_digest(commitment):
            raise WorkContextSnapshotError("context commitment is not a sha256 digest")
        return CONTEXT_SNAPSHOT_TOKEN_PREFIX + commitment

    @classmethod
    def _digest_from_token(cls, token: str) -> str:
        if not isinstance(token, str) or not token.startswith(CONTEXT_SNAPSHOT_TOKEN_PREFIX):
            raise WorkContextSnapshotError("unsupported context snapshot token")
        digest = token[len(CONTEXT_SNAPSHOT_TOKEN_PREFIX):]
        if not cls._valid_digest(digest):
            raise WorkContextSnapshotError("context snapshot token has an invalid digest")
        return digest

    @classmethod
    def _context_commitment(cls, payload: dict[str, Any]) -> str:
        receipt = payload.get("receipt")
        digest = receipt.get("context_sha256") if isinstance(receipt, dict) else None
        if not cls._valid_digest(digest):
            raise WorkContextSnapshotError(
                "context snapshot is missing a valid verified context commitment"
            )
        return str(digest)

    @staticmethod
    def _stable_payload(payload: dict[str, Any]) -> dict[str, Any]:
        """Return the exact semantic payload covered by ``context_sha256``.

        The verified-context commitment excludes only process-local
        ``generation``/``command`` fields. Persisting them under that commitment
        would violate content-address uniqueness, so storage follows the same
        scope exactly.
        """
        stable = copy.deepcopy(payload)
        for field in _VOLATILE_CONTEXT_FIELDS:
            stable.pop(field, None)
        return stable

    @staticmethod
    def _canonical_bytes(payload: dict[str, Any]) -> bytes:
        try:
            raw = json.dumps(
                payload,
                sort_keys=True,
                ensure_ascii=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise ValueError("context snapshot must be canonical JSON") from exc
        if len(raw) > DEFAULT_MAX_CONTEXT_BYTES:
            raise WorkContextSnapshotError(
                f"context snapshot exceeds {DEFAULT_MAX_CONTEXT_BYTES} bytes"
            )
        return raw

    def put_json(self, payload: dict[str, Any]) -> str:
        raise WorkContextSnapshotError("Historical context snapshot storage has been removed")

    def get_json(self, token: str) -> dict[str, Any]:
        raise WorkContextSnapshotError("Historical context snapshot storage has been removed")


__all__ = [
    "CONTEXT_SNAPSHOT_TOKEN_PREFIX",
    "DEFAULT_MAX_CONTEXT_BYTES",
    "DEFAULT_MAX_SNAPSHOTS",
    "DEFAULT_MAX_TOTAL_BYTES",
    "WorkContextSnapshotError",
    "WorkContextSnapshotStore",
]
