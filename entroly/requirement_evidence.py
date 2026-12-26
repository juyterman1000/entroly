"""Host-only evidence for one approved contract and its exact UTF-8 source.

The host approves the mapping from rule IDs to passages. Matching the bytes
cannot establish that a passage means the same thing as the executable rule.
"""

from __future__ import annotations

from hashlib import sha256
import json

from .domain_oracles import load_contract_domain
from .shipping_oracle import parse, require

_FIELDS = {"source_sha256", "fragment_sha256", "byte_start", "byte_end"}


def _digest(raw: bytes) -> str:
    return "sha256:" + sha256(raw).hexdigest()


def approved_domain(raw: bytes, source: bytes | None):
    """Validate the ordinary domain and any mandatory byte receipts together."""
    doc = parse(raw)
    require(type(doc) is dict)
    if "evidence" not in doc:
        require(source is None)
        return load_contract_domain(raw), ()
    require(type(source) is bytes and 0 < len(source) <= 65536)
    source.decode("utf-8", errors="strict")
    evidence = doc.pop("evidence")
    domain = load_contract_domain(json.dumps(doc, allow_nan=False).encode())
    require(type(evidence) is dict and set(evidence) == {r.id for r in domain.rules})
    digest = _digest(source)
    spans = []
    for item in evidence.values():
        require(type(item) is dict and set(item) == _FIELDS)
        start, end = item["byte_start"], item["byte_end"]
        require(
            type(start) is int and type(end) is int and 0 <= start < end <= len(source)
        )
        fragment = source[start:end]
        require(bool(fragment.decode("utf-8", errors="strict").strip()))
        require(item["source_sha256"] == digest)
        require(item["fragment_sha256"] == _digest(fragment))
        spans.append((start, end))
    return domain, tuple(spans)


def compress_approved_source(
    contract: bytes, source: bytes, *, query: str = "", budget_tokens: int = 1200
):
    """Return a local working view. Verification always uses the originals."""
    from .evidence_locked_compression import compress_evidence_locked

    require(type(contract) is bytes and 0 < len(contract) <= 65536)
    _, spans = approved_domain(contract, source)
    require(bool(spans))
    return compress_evidence_locked(
        source.decode("utf-8"),
        query=query,
        budget_tokens=budget_tokens,
        required_spans=spans,
    )
