"""Explicit compression data and mathematical helpers; historical storage is retired."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator


@dataclass(slots=True)
class StoredSpan:
    span_id: str
    receipt_id: str
    start_line: int
    end_line: int
    content: str
    reason: str = "budget"
    source_id: str = ""
    start_char: int | None = None
    end_char: int | None = None
    content_sha256: str = ""
    created_ns: int = field(default_factory=time.time_ns)
    retrieval_count: int = 0
    retrieved_tokens: int = 0
    last_retrieved_ns: int = 0
    retrieval_ids: list[str] = field(default_factory=list)

    @property
    def token_estimate(self) -> int:
        return _estimate_tokens(self.content)

    def record_retrieval(
        self,
        *,
        tokens: int | None = None,
        retrieved_ns: int | None = None,
        retrieval_id: str | None = None,
    ) -> bool:
        if retrieval_id is not None and retrieval_id in self.retrieval_ids:
            return False
        self.retrieval_count += 1
        self.retrieved_tokens += max(0, self.token_estimate if tokens is None else int(tokens))
        self.last_retrieved_ns = time.time_ns() if retrieved_ns is None else int(retrieved_ns)
        if retrieval_id is not None:
            self.retrieval_ids.append(retrieval_id)
        return True

    def as_dict(self, *, include_internal: bool = False) -> dict[str, object]:
        data = asdict(self)
        if not include_internal:
            data.pop("retrieval_ids", None)
        return data


@dataclass(slots=True)
class StoredCompression:
    receipt_id: str
    original_hash: str
    original_tokens: int
    compressed_tokens: int
    spans: list[StoredSpan]
    metadata: dict[str, object] = field(default_factory=dict)
    created_ns: int = field(default_factory=time.time_ns)
    retrieval_count: int = 0
    last_retrieved_ns: int | None = None
    savings_tier: str = "measured"

    @property
    def gross_saved_tokens(self) -> int:
        return max(0, self.original_tokens - self.compressed_tokens)

    @property
    def retrieved_tokens(self) -> int:
        return sum(max(0, span.retrieved_tokens) for span in self.spans)

    @property
    def repeated_expansion_tokens(self) -> int:
        return sum(
            max(0, span.retrieval_count - 1) * span.token_estimate
            for span in self.spans
        )

    @property
    def net_realized_saved_tokens(self) -> int:
        return max(
            0,
            self.gross_saved_tokens
            - self.retrieved_tokens
            - self.repeated_expansion_tokens,
        )

    def savings_record(self) -> dict[str, object]:
        confidence = str(self.metadata.get("savings_confidence", "measured"))
        return {
            "receipt_id": self.receipt_id,
            "original_tokens": self.original_tokens,
            "compressed_tokens": self.compressed_tokens,
            "gross_saved_tokens": self.gross_saved_tokens,
            "retrieved_tokens": self.retrieved_tokens,
            "repeated_expansion_tokens": self.repeated_expansion_tokens,
            "net_realized_saved_tokens": self.net_realized_saved_tokens,
            "confidence": confidence,
        }

    @property
    def gross_tokens_saved(self) -> int:
        return self.gross_saved_tokens

    @property
    def net_tokens_saved(self) -> int:
        return self.net_realized_saved_tokens

    def as_dict(self, *, include_internal: bool = False) -> dict[str, object]:
        data = asdict(self)
        data["spans"] = [
            span.as_dict(include_internal=include_internal) for span in self.spans
        ]
        data["gross_tokens_saved"] = self.gross_tokens_saved
        data["net_tokens_saved"] = self.net_tokens_saved
        return data


class RecoveryStorageRemovedError(RuntimeError):
    """Recovery cannot use historical state."""


class CompressionRetrievalStore:
    """Compatibility facade with no disk or in-process historical storage."""
    __slots__ = ()

    def __init__(self, *args: Any, **kwargs: Any):
        pass

    def put(self, *args: Any, **kwargs: Any) -> StoredCompression:
        raise RecoveryStorageRemovedError("Compression recovery storage has been removed")

    put_exact_spans = put

    def get_receipt(self, *args: Any, **kwargs: Any) -> None:
        return None

    get_span = get_receipt
    retrieve_span = get_receipt
    retrieve_span_excerpt = get_receipt
    realized_savings = get_receipt

    def list_receipts(self, *args: Any, **kwargs: Any) -> list:
        return []

    search = list_receipts
    search_exact_excerpts = list_receipts

    def realized_savings_summary(self) -> dict[str, Any]:
        return {"status": "removed", "measurement_available": False}

    savings_summary = realized_savings_summary


def _estimate_tokens(text: str) -> int:
    return max(1, len(_exact_bytes(text or "")) // 4)


def _count_o200k_tokens(text: str) -> int:
    from .tokens import count_tokens

    return count_tokens(text)


def _bounded_exact_excerpt(
    content: str,
    query: str,
    max_tokens: int,
) -> tuple[str, bool]:
    """Slice exact source windows under an exact or conservative token cap."""
    from .ccr import slice_recovery_content

    budget = int(max_tokens)
    if budget < 32:
        raise ValueError("max_tokens must be at least 32")
    structured = _query_local_json_object(content, query, budget)
    if structured is not None:
        return structured, True
    definition = _query_local_python_definition(content, query, budget)
    if definition is not None:
        return definition, True
    complete_line = _query_local_complete_line(content, query, budget)
    if complete_line is not None:
        return complete_line, True
    excerpt, was_sliced = slice_recovery_content(content, query, budget)
    for _ in range(4):
        observed = _count_o200k_tokens(excerpt) if excerpt else 0
        if observed <= budget:
            return excerpt, was_sliced
        budget = max(32, int(budget * max_tokens / observed * 0.95))
        excerpt, was_sliced = slice_recovery_content(content, query, budget)
    if excerpt and _count_o200k_tokens(excerpt) > max_tokens:
        raise RuntimeError("exact recovery excerpt could not satisfy its token cap")
    return excerpt, was_sliced


_EXCERPT_TERM_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]{2,}")
_EXACT_EXCERPT_GAP = (
    "\n\n[... exact excerpt gap; retrieve full source by handle ...]\n\n"
)
_MAX_PYTHON_EXCERPT_SOURCE_CHARS = 262_144


def _query_local_python_definition(
    content: str,
    query: str,
    max_tokens: int,
) -> str | None:
    """Keep one unambiguous named Python definition whole when it fits.

    This is an exact historical source block, not a dependency closure or a
    current-code/answer-sufficiency claim. Parse only bounded valid Python;
    ambiguous names, oversized units and unsupported syntax use the existing
    excerpt fallbacks. Source is never executed.
    """
    if len(content) > _MAX_PYTHON_EXCERPT_SOURCE_CHARS:
        return None
    if not re.search(
        r"(?:\A|[\r\n])[ \t\f]*(?:async[ \t]+def|def|class)[ \t]+", content
    ):
        return None
    if _count_o200k_tokens(content) <= max_tokens:
        return None
    terms = {term.casefold() for term in _EXCERPT_TERM_RE.findall(query)}
    if not terms:
        return None

    import ast

    try:
        tree = ast.parse(content)
    except (SyntaxError, ValueError, UnicodeError, RecursionError):
        return None
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and node.name.casefold() in terms
    ]
    if len(matches) != 1:
        return None
    node = matches[0]
    first_line = min([node.lineno, *(item.lineno for item in node.decorator_list)])
    # AST line numbers follow Python's universal newlines, not str.splitlines:
    # U+2028 inside a string literal must not shift the selected source block.
    starts = [0, *(match.end() for match in re.finditer(r"\r\n|\r|\n", content))]
    start = starts[first_line - 1]
    end = starts[node.end_lineno] if node.end_lineno < len(starts) else len(content)
    exact = content[start:end]
    rendered = (
        (_EXACT_EXCERPT_GAP if start else "")
        + exact
        + (_EXACT_EXCERPT_GAP if end < len(content) else "")
    )
    return rendered if _count_o200k_tokens(rendered) <= max_tokens else None


def _query_local_complete_line(
    content: str,
    query: str,
    max_tokens: int,
) -> str | None:
    """Keep the strongest complete source line, then spend spare budget on lead.

    A character-ratio slice can end inside an identifier even while satisfying
    its exact token cap. Recovery evidence is safer when a fitting query-local
    line is indivisible: preserve it byte-for-byte and only trim optional lead
    context around the explicit provenance gap.
    """
    if not content or _count_o200k_tokens(content) <= max_tokens:
        return None
    terms = {term.casefold() for term in _EXCERPT_TERM_RE.findall(query)}
    if not terms:
        return None
    lowered = content.casefold()
    frequencies = {term: max(1, lowered.count(term)) for term in terms}
    offset = 0
    candidates: list[tuple[float, int, int, int, str]] = []
    for line_with_ending in content.splitlines(keepends=True):
        line = line_with_ending.rstrip("\r\n")
        folded = line.casefold()
        score = sum(
            len(term) / frequencies[term]
            for term in sorted(terms)
            if term in folded
        )
        if score > 0:
            tokens = _count_o200k_tokens(line)
            candidates.append((score, -tokens, -offset, offset, line))
        offset += len(line_with_ending)
    if not candidates:
        return None

    _, negated_tokens, _, local_start, local = max(candidates)
    if -negated_tokens > max_tokens:
        return None
    gap = _EXACT_EXCERPT_GAP
    if local_start == 0:
        candidate = local + gap
        return candidate if _count_o200k_tokens(candidate) <= max_tokens else None
    if _count_o200k_tokens(gap + local) > max_tokens:
        return None

    # Binary-search the largest exact source prefix that leaves the complete
    # local line and marker inside the public token ceiling.
    low = 0
    high = local_start
    while low < high:
        middle = (low + high + 1) // 2
        candidate = content[:middle] + gap + local
        if _count_o200k_tokens(candidate) <= max_tokens:
            low = middle
        else:
            high = middle - 1
    return content[:low] + gap + local


def _json_object_ranges(content: str) -> list[tuple[int, int]]:
    """Return exact balanced JSON object byte ranges, including nested ones."""
    ranges: list[tuple[int, int]] = []
    stack: list[int] = []
    in_string = False
    escaped = False
    for index, character in enumerate(content):
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            stack.append(index)
        elif character == "}" and stack:
            ranges.append((stack.pop(), index + 1))
    return ranges


def _query_local_json_object(
    content: str,
    query: str,
    max_tokens: int,
) -> str | None:
    """Select one complete, exact source JSON object when it fits the cap."""
    stripped = content.lstrip()
    if not stripped.startswith(("[", "{")):
        return None
    terms = {term.casefold() for term in _EXCERPT_TERM_RE.findall(query)}
    if not terms:
        return None
    lowered = content.casefold()
    frequencies = {term: max(1, lowered.count(term)) for term in terms}
    candidates: list[tuple[float, int, int, int, str]] = []
    for start, end in _json_object_ranges(content):
        exact = content[start:end]
        try:
            value = json.loads(exact)
        except json.JSONDecodeError:
            continue
        if not isinstance(value, dict):
            continue
        candidate = exact.casefold()
        score = sum(
            len(term) / frequencies[term]
            for term in sorted(terms)
            if term in candidate
        )
        if score <= 0:
            continue
        tokens = _count_o200k_tokens(exact)
        candidates.append((score, -tokens, -start, tokens, exact))
    if not candidates:
        return None
    best = max(candidates)
    return best[4] if best[3] <= max_tokens else None


def _exact_bytes(text: str) -> bytes:
    """Exact bytes for text that may carry unpaired surrogates.

    Content reaching this store is read with ``errors="surrogateescape"`` (see
    ``cli_recover.cmd_compress``), so a byte that is not valid UTF-8 arrives as
    a lone surrogate. ``surrogatepass`` round-trips those; a bare
    ``encode("utf-8")`` raises on them, and ``errors="ignore"`` silently deletes
    them.
    """
    return text.encode("utf-8", "surrogatepass")


def _sha256_text(text: str) -> str:
    """Content address over exact bytes.

    NOT ``errors="ignore"``. That deleted every unencodable character before
    hashing, so a file holding a raw non-UTF-8 byte addressed identically to the
    same file with that byte removed. ``put`` short-circuits on a known
    ``receipt_id`` and returns the item already stored, so the collision handed
    back the WRONG original -- a silent integrity break in the one function the
    recovery contract rests on.

    ``surrogatepass`` is byte-identical to ``errors="ignore"`` for any text
    without surrogates, so every content address already on disk is unchanged.
    """
    return hashlib.sha256(_exact_bytes(text)).hexdigest()


def _short_hash(text: str) -> str:
    return _sha256_text(text)[:16]


__all__ = ["CompressionRetrievalStore", "StoredCompression", "StoredSpan"]
