"""Explicit content verification and ranking helpers; historical recovery is retired."""

from __future__ import annotations

import hashlib
import re
from typing import Any


def _content_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _retrieval_handle(source: str, original_content: str) -> str:
    digest = hashlib.sha256(
        f"{source}\0{original_content}".encode("utf-8")
    ).hexdigest()
    return f"ccr:{digest[:24]}"


_RECOVERY_TERM_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]{2,}")
_RECOVERY_GAP = "\n\n[... exact excerpt gap; retrieve full source by handle ...]\n\n"


def slice_recovery_content(
    content: str,
    query: str,
    token_budget: int,
) -> tuple[str, bool]:
    """Return a bounded provenance-preserving slice of an oversized source.

    One third of the character budget preserves the source lead, a strong prior
    for prose and declarations. The remainder selects an exact query-local
    window, a strong prior for code, logs, and long documents. No generated
    summary is introduced: emitted excerpts are exact spans and omitted text is
    marked.
    """
    if not content or token_budget < 32:
        return "", False
    max_chars = token_budget * 4
    if len(content) <= max_chars:
        return content, False

    payload_chars = max_chars - len(_RECOVERY_GAP)
    if payload_chars <= 0:
        return "", False
    lead_chars = payload_chars // 3
    local_chars = payload_chars - lead_chars
    lead = content[:lead_chars]

    query_terms = {
        term.lower() for term in _RECOVERY_TERM_RE.findall(query)
    }
    lowered = content.lower()
    term_frequency = {term: max(1, lowered.count(term)) for term in query_terms}
    latest_start = max(lead_chars, len(content) - local_chars)
    starts = {lead_chars}
    for term in query_terms:
        for match in re.finditer(re.escape(term), lowered[lead_chars:]):
            centered = lead_chars + match.start() - local_chars // 2
            starts.add(min(latest_start, max(lead_chars, centered)))

    def rank(start: int) -> tuple[float, float, int]:
        window = lowered[start:start + local_chars]
        coverage = 0.0
        centrality = 0.0
        center = local_chars / 2.0
        for term in query_terms:
            weight = len(term) / term_frequency[term]
            positions = [
                match.start() for match in re.finditer(re.escape(term), window)
            ]
            if not positions:
                continue
            coverage += weight
            centrality += weight * max(
                max(
                    0.0,
                    1.0 - abs((position + len(term) / 2.0) - center) / max(1.0, center),
                )
                for position in positions
            )
        return (
            coverage,
            centrality,
            -start,
        )

    local_start = max(starts, key=rank)
    local = content[local_start:local_start + local_chars]
    return f"{lead}{_RECOVERY_GAP}{local}", True


class CcrHandleCollision(RuntimeError):
    """Two different payloads addressed by one handle.

    A handle is ``sha256(source + NUL + content)`` truncated to 24 hex
    characters, so it carries 96 bits. That is a compact identifier and it is
    not a guarantee: at 96 bits two distinct payloads can share a handle.

    Before, an existing entry was replaced unconditionally, so a collision
    silently substituted one payload for another under an identifier the caller
    had already been handed and may already have published. Recovery would then
    return bytes that were never compressed, while every digest in the entry
    agreed with the substitute -- an internally consistent lie, and the one
    failure mode a content-addressed store exists to rule out.

    Identical content under the same handle is not a collision; it is the same
    payload re-stored, which is idempotent and allowed. Only differing content
    raises, and it raises rather than overwriting, because the stored payload is
    the one some handle already promises.
    """


class RecoveryStorageRemovedError(RuntimeError):
    """No original text is retained for a future lookup."""


class CompressedContextStore:
    """Retired compatibility facade; even explicit construction retains nothing."""
    __slots__ = ()

    def __init__(self, max_entries: int = 500):
        pass

    def store(self, *args: Any, **kwargs: Any) -> str:
        raise RecoveryStorageRemovedError("Exact recovery storage has been removed")

    def retrieve(self, *args: Any, **kwargs: Any) -> None:
        return None

    retrieve_or_materialize = retrieve

    def list_available(self) -> list:
        return []

    def clear(self) -> None:
        pass

    def stats(self) -> dict[str, Any]:
        return {"status": "removed", "measurement_available": False,
                "entries": 0, "sources": 0, "max_entries": 0,
                "total_stored": 0, "total_retrieved": 0,
                "tokens_in_store": 0, "tokens_compressed": 0,
                "tokens_recoverable": 0}


def capture_recoverable_fragments(
    fragments: list[dict[str, Any]], fragment_lookup: Any,
    store: CompressedContextStore | None = None,
) -> list[str]:
    """Do not issue handles to unavailable historical content."""
    for fragment in fragments:
        fragment.pop("retrieval_handle", None)
        fragment["recoverable"] = False
    return []


def hierarchical_context_fragments(
    hcc_result: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return the fragments represented by a rendered hierarchical context.

    Level 3 fragments are full resolution. Level 2 fragments are rendered
    skeletons and therefore need eager CCR handles. Level 1 remains lazily
    recoverable by the visible source paths in its overview map.
    """
    return [
        *hcc_result.get("level3_fragments", []),
        *hcc_result.get("level2_fragments", []),
    ]


def capture_ranked_recovery_candidates(
    excluded: list[dict[str, Any]], fragment_lookup: Any, *,
    selected_sources: set[str] | None = None, selected_keys: set[str] | None = None,
    max_candidates: int = 8, store: CompressedContextStore | None = None,
) -> list[dict[str, Any]]:
    """Historical replay is unavailable; do not advertise recovery candidates."""
    return []


def get_ccr_store(max_entries: int = 500) -> CompressedContextStore:
    return CompressedContextStore()
