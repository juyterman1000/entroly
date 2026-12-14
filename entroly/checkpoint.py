"""Pure fragment helpers and fail-closed compatibility for retired checkpoints."""

from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .checkpoint_relevance import (
    CheckpointMatch,
    CheckpointRelevancePolicy,
    render_recovery_context,
)

from .native_status import usable_core as _usable_core

# Ask the shared gate rather than importing the core directly. A bare
# `import entroly_core` here took the Rust ContextFragment even when the engine
# had already refused that same core as below the minimum version, so one
# module built fragments the other could not accept:
#   TypeError: ContextFragment.__new__() got an unexpected keyword 'recency_score'
_core = _usable_core()
if _core is not None:
    ContextFragment = _core.ContextFragment
else:
    from dataclasses import dataclass as _dataclass

    @_dataclass
    class ContextFragment:  # type: ignore[no-redef]
        """Pure-Python fallback when the native engine is absent or unusable."""
        fragment_id: str
        content: str
        token_count: int
        source: str = ""
        recency_score: float = 1.0
        frequency_score: float = 0.0
        semantic_score: float = 0.0
        entropy_score: float = 0.5
        turn_created: int = 0
        turn_last_accessed: int = 0
        access_count: int = 0
        is_pinned: bool = False
        simhash: int = 0

logger = logging.getLogger("entroly.checkpoint")

# Checkpoint schema version — increment when serialization format changes.
# Migration functions handle loading older versions.
CHECKPOINT_SCHEMA_VERSION = 2


@dataclass
class Checkpoint:
    """Explicit caller-owned snapshot data, not a storage mechanism."""

    checkpoint_id: str
    """Unique ID for this checkpoint (timestamp-based)."""

    timestamp: float
    """Unix timestamp when this checkpoint was created."""

    current_turn: int
    """The turn number at checkpoint time."""

    fragments: list[dict[str, Any]]
    """Serialized context fragments."""

    dedup_fingerprints: dict[str, int]
    """fragment_id -> SimHash fingerprint mapping."""

    co_access_data: dict[str, dict[str, int]]
    """Pre-fetcher co-access counts."""

    metadata: dict[str, Any]
    """Custom metadata (task plan, current step, instance_id, etc.)."""

    stats: dict[str, Any]
    """Performance stats at checkpoint time."""


def _fragment_to_dict(frag: ContextFragment, include_content: bool = True) -> dict[str, Any]:
    """Serialize a ContextFragment to a JSON-safe dict.

    Args:
        include_content: If False, store only a SHA-256 content hash instead
            of raw source code.  This prevents user code from persisting on
            disk in plaintext while still allowing dedup verification on
            restore.  Content can be re-read from the filesystem via
            ``source`` (the file path) when the checkpoint is loaded.
    """
    d: dict[str, Any] = {
        "fragment_id": frag.fragment_id,
        "token_count": frag.token_count,
        "source": frag.source,
        "recency_score": round(frag.recency_score, 6),
        "frequency_score": round(frag.frequency_score, 6),
        "semantic_score": round(frag.semantic_score, 6),
        "entropy_score": round(frag.entropy_score, 6),
        "turn_created": frag.turn_created,
        "turn_last_accessed": frag.turn_last_accessed,
        "access_count": frag.access_count,
        "is_pinned": frag.is_pinned,
        "simhash": frag.simhash,
    }
    if include_content:
        d["content"] = frag.content
    else:
        # Store only a hash — enough to verify integrity on reload,
        # but impossible to reconstruct original source from.
        d["content_hash"] = hashlib.sha256(frag.content.encode()).hexdigest()
        d["content"] = ""  # empty sentinel; re-read from source on restore
    return d


def _dict_to_fragment(d: dict[str, Any]) -> ContextFragment:
    """Deserialize a dict back to a ContextFragment."""
    frag = ContextFragment(
        fragment_id=d["fragment_id"],
        content=d["content"],
        token_count=d["token_count"],
        source=d.get("source", ""),
    )
    frag.recency_score = d.get("recency_score", 0.0)
    frag.frequency_score = d.get("frequency_score", 0.0)
    frag.semantic_score = d.get("semantic_score", 0.0)
    frag.entropy_score = d.get("entropy_score", 0.5)
    frag.turn_created = d.get("turn_created", 0)
    frag.turn_last_accessed = d.get("turn_last_accessed", 0)
    frag.access_count = d.get("access_count", 0)
    frag.is_pinned = d.get("is_pinned", False)
    frag.simhash = d.get("simhash", 0)
    return frag


def _merge_fragments(
    local: list[dict[str, Any]], remote: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Merge fragment lists from different instances.

    Conflict resolution: most-recent-writer-wins with access_count tiebreaker.
    Uses Pitman-Yor lifecycle management.
    """
    merged: dict[str, dict[str, Any]] = {f["fragment_id"]: f for f in local}

    for rf in remote:
        fid = rf["fragment_id"]
        if fid not in merged:
            merged[fid] = rf
        else:
            local_f = merged[fid]
            # Prefer the version with more recent access
            if rf.get("turn_last_accessed", 0) > local_f.get("turn_last_accessed", 0):
                merged[fid] = rf
            elif rf.get("turn_last_accessed", 0) == local_f.get("turn_last_accessed", 0):
                # Tiebreak: higher access_count wins
                if rf.get("access_count", 0) > local_f.get("access_count", 0):
                    merged[fid] = rf

    return list(merged.values())


_EBBINGHAUS_LAMBDA = 0.01


class PersistenceRemovedError(RuntimeError):
    """The requested durable operation is no longer implemented."""


class CheckpointManager:
    """Compatibility boundary only; no files, identities, peers or retained state.

    Legacy constructor arguments are accepted to avoid incidental import and
    construction failures. They never enable storage or history.
    """

    def __init__(
        self,
        checkpoint_dir: str | Path,
        auto_interval: int = 0,
        max_checkpoints: int = 0,
        instance_id: str | None = None,
        peer_retention_seconds: float | None = None,
        max_total_checkpoints: int | None = None,
    ):
        pass

    def should_auto_checkpoint(self) -> bool:
        return False

    def save(
        self,
        fragments: list[ContextFragment],
        dedup_fingerprints: dict[str, int],
        co_access_data: dict[str, dict[str, int]],
        current_turn: int,
        metadata: dict[str, Any] | None = None,
        stats: dict[str, Any] | None = None,
    ) -> str:
        raise PersistenceRemovedError("Persistent checkpoint storage has been removed")

    def load_latest(self) -> Checkpoint | None:
        return None

    def load_by_id(self, checkpoint_id: str) -> Checkpoint | None:
        return None

    def find_relevant(
        self, query: str, *, project: str = "", now: float | None = None,
        policy: CheckpointRelevancePolicy | None = None,
    ) -> CheckpointMatch | None:
        return None

    def list_checkpoints(self) -> list[dict[str, Any]]:
        return []

    def merge_from_peers(self, local_fragments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return list(local_fragments)

    @staticmethod
    def render_recovery_context(match: CheckpointMatch) -> str:
        return render_recovery_context(match)

    @staticmethod
    def render_checkpoint_context(checkpoint: Checkpoint) -> str:
        return render_recovery_context(
            CheckpointMatch(
                checkpoint=checkpoint, score=0.0, lexical_score=0.0,
                source_score=0.0, project_score=0.0, recency_score=0.0,
                matched_terms=(),
            )
        )

    def apply_ebbinghaus_decay(
        self, fragments: list[dict[str, Any]], current_tick: int,
    ) -> list[dict[str, Any]]:
        return [
            fragment for fragment in fragments
            if math.exp(-_EBBINGHAUS_LAMBDA *
                        max(0, current_tick - fragment.get("turn_last_accessed", 0))) >= 0.05
        ]

    def restore_fragments(self, checkpoint: Checkpoint) -> list[ContextFragment]:
        return [_dict_to_fragment(d) for d in checkpoint.fragments]

    def stats(self) -> dict[str, Any]:
        return {
            "status": "removed",
            "total_checkpoints": 0,
            "own_checkpoints": 0,
            "peer_checkpoints": 0,
            "total_size_bytes": 0,
            "total_size_mb": 0.0,
            "tool_calls_since_last": 0,
            "auto_interval": 0,
        }
