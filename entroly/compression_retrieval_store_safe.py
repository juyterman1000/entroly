"""Pure compatibility helpers for retired compression storage."""

from __future__ import annotations

import copy
import errno
import hashlib
import json
import logging
import math
import os
import re
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import compression_retrieval_store as _legacy_module
from .compression_retrieval_store import (
    CompressionRetrievalStore as _LegacyCompressionRetrievalStore,
    StoredCompression,
    StoredSpan,
    _EXCERPT_TERM_RE,
    _bounded_exact_excerpt,
    _count_o200k_tokens,
    _estimate_tokens,
    _sha256_text,
    _short_hash,
)

logger = logging.getLogger("entroly.compression_retrieval_store")

_SCOPE_METADATA_KEY = "_entroly_scope_sha256"
_ACCOUNTING_EXHAUSTED_KEY = "retrieval_accounting_exhausted"
_ACCOUNTING_CONFIDENCE_KEY = "retrieval_accounting_confidence"
_DEFAULT_MAX_BYTES = 256 * 1024 * 1024
_DEFAULT_MAX_RETRIEVAL_IDS = 4096
_MAX_IDENTIFIER_CHARS = 512
_MAX_QUERY_CHARS = 32_768
_MAX_SEARCH_LIMIT = 100
_MAX_METADATA_ITEMS = 64
_MAX_METADATA_DEPTH = 4
_MAX_METADATA_STRING_CHARS = 2048
_METADATA_SENSITIVE_WORDS = frozenset(
    {
        "AUTH",
        "COOKIE",
        "CREDENTIAL",
        "CREDENTIALS",
        "PASSWORD",
        "PASSWD",
        "PROMPT",
        "QUERY",
        "SECRET",
        "SESSION",
        "TEXT",
        "TOKEN",
    }
)
_METADATA_CONTENT_WORDS = frozenset({"CONTENT", "INPUT", "OUTPUT", "PAYLOAD"})
_SAFE_METADATA_KEY_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


def _hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def derive_recovery_scope(path: str | Path | None, *, scope_id: str | None = None) -> tuple[str, str]:
    """Hash only explicitly supplied inputs, never environment or filesystem state."""
    canonical = json.dumps({"version": 1, "store": str(path) if path is not None else None,
                            "scope": scope_id}, sort_keys=True, separators=(",", ":"))
    return canonical, _hash_text(canonical)


def _validate_identifier(value: str | None, *, name: str, optional: bool = False) -> str | None:
    if value is None and optional:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    if (
        len(value) > _MAX_IDENTIFIER_CHARS
        or "\x00" in value
        or any(ord(character) < 32 for character in value)
    ):
        raise ValueError(f"{name} is not a safe bounded identifier")
    return value


def _metadata_key_words(key: str) -> set[str]:
    return {word for word in re.split(r"[^A-Z0-9]+", key.upper()) if word}


def _safe_metadata_value(value: object, *, depth: int) -> object:
    if depth > _MAX_METADATA_DEPTH:
        return "[depth-limit]"
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return value[:_MAX_METADATA_STRING_CHARS]
    if isinstance(value, dict):
        output: dict[str, object] = {}
        for index, (raw_key, child) in enumerate(value.items()):
            if index >= _MAX_METADATA_ITEMS:
                output["_truncated"] = True
                break
            key = str(raw_key)
            if not _SAFE_METADATA_KEY_RE.fullmatch(key):
                continue
            output[key] = _safe_metadata_value(child, depth=depth + 1)
        return output
    if isinstance(value, (list, tuple)):
        return [
            _safe_metadata_value(child, depth=depth + 1)
            for child in list(value)[:_MAX_METADATA_ITEMS]
        ]
    return str(value)[:_MAX_METADATA_STRING_CHARS]


def sanitize_recovery_metadata(metadata: dict[str, object] | None) -> dict[str, object]:
    """Return bounded metadata without raw prompts, secrets, or identity tokens."""
    output: dict[str, object] = {}
    for index, (raw_key, value) in enumerate(dict(metadata or {}).items()):
        if index >= _MAX_METADATA_ITEMS:
            output["_truncated"] = True
            break
        key = str(raw_key)
        if not _SAFE_METADATA_KEY_RE.fullmatch(key):
            continue
        if key == _SCOPE_METADATA_KEY:
            continue
        words = _metadata_key_words(key)
        if words & (_METADATA_SENSITIVE_WORDS | _METADATA_CONTENT_WORDS):
            serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
            output[f"{key}_sha256"] = _hash_text(serialized)
            output[f"{key}_length"] = len(serialized)
            continue
        output[key] = _safe_metadata_value(value, depth=0)
    return output


def _snapshot_span(span: StoredSpan | None) -> StoredSpan | None:
    if span is None:
        return None
    return replace(span, retrieval_ids=list(span.retrieval_ids))


def _snapshot_item(item: StoredCompression | None) -> StoredCompression | None:
    if item is None:
        return None
    return replace(
        item,
        spans=[_snapshot_span(span) for span in item.spans if span is not None],
        metadata=copy.deepcopy(item.metadata),
    )


CompressionRetrievalStore = _LegacyCompressionRetrievalStore

__all__ = ["CompressionRetrievalStore", "StoredCompression", "StoredSpan",
           "derive_recovery_scope", "sanitize_recovery_metadata"]
