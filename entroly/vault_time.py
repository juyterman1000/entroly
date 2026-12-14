"""Retired historical belief ledger; explicit hash and version helpers remain."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

LEDGER_SCHEMA = "entroly.belief-ledger.v1"
_RECORD_HASH_FIELD = "record_sha256"

class LedgerIntegrityError(RuntimeError):
    """The ledger is unreadable or its hash chain is broken."""


class BeliefRedactedError(RuntimeError):
    """The requested body was deliberately redacted — not an integrity failure."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_when(when: str | datetime) -> str:
    """Normalize a query instant to a sortable UTC ISO string."""
    if isinstance(when, datetime):
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        return when.astimezone(timezone.utc).isoformat()
    dt = datetime.fromisoformat(when)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _record_hash(record: dict[str, Any]) -> str:
    payload = {k: v for k, v in record.items() if k != _RECORD_HASH_FIELD}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class BeliefVersion:
    """One immutable version of a belief, as recorded in the ledger."""
    seq: int
    tx_time: str
    valid_time: str
    claim_id: str
    entity: str
    status: str
    confidence: float
    sources: tuple[str, ...]
    title: str
    body_sha256: str
    backfilled: bool = False
    redacted: bool = False

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> "BeliefVersion":
        return cls(
            seq=int(rec["seq"]),
            tx_time=str(rec["tx_time"]),
            valid_time=str(rec.get("valid_time", "")),
            claim_id=str(rec.get("claim_id", "")),
            entity=str(rec.get("entity", "")),
            status=str(rec.get("status", "unknown")),
            confidence=float(rec.get("confidence", 0.0)),
            sources=tuple(rec.get("sources", ())),
            title=str(rec.get("title", "")),
            body_sha256=str(rec.get("body_sha256", "")),
            backfilled=bool(rec.get("backfilled", False)),
        )


class BeliefLedger:
    """Historical belief storage is unavailable."""

    __slots__ = ()

    def __init__(self, *args: Any, **kwargs: Any):
        pass

    def _removed(self, *args: Any, **kwargs: Any) -> Any:
        raise LedgerIntegrityError("Historical belief ledger has been removed")

    record = _removed
    seed_from_current = _removed
    redact = _removed
    body_of = _removed
    as_of = _removed
    diff = _removed
    timeline = _removed

    def verify_chain(self) -> dict[str, Any]:
        return {"status": "removed", "measurement_available": False}
