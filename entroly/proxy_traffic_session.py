"""Request-local AI Traffic Value attribution and session compatibility."""

from __future__ import annotations

import re
import threading
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping

_SOURCE_RE = re.compile(r"[^a-z0-9_.-]+")
_MAX_ITEMS = 32
_MAX_META = 1000
ATTRIBUTION_SCHEMA = "entroly.value-attribution.v1"


class ValueTier(str, Enum):
    MEASURED = "measured"
    ESTIMATED = "estimated"
    OPPORTUNITY = "opportunity"


class AccountingRole(str, Enum):
    ADDITIVE = "additive"
    ADJUSTMENT = "adjustment"
    EXPLANATORY = "explanatory"
    PROTECTED = "protected"


class EvidenceSource(str, Enum):
    LOCAL_OBSERVATION = "local_observation"
    PROVIDER_USAGE = "provider_usage"
    MEASURED_COUNTERFACTUAL = "measured_counterfactual"
    MODELLED = "modelled"


def _name(value: object) -> str:
    text = _SOURCE_RE.sub("_", str(value or "other").strip().lower()).strip("_.-")
    return (text or "other")[:64]


def _details(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if not value:
        return {}
    return {
        _name(key): item
        for key, item in list(value.items())[:12]
        if item is None or isinstance(item, (bool, int, float))
    }


@dataclass(frozen=True, slots=True)
class ValueContribution:
    source: str
    tier: ValueTier
    role: AccountingRole
    tokens: int = 0
    micro_usd: int | None = None
    evidence_source: EvidenceSource = EvidenceSource.LOCAL_OBSERVATION
    headline_included: bool = False
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", _name(self.source))
        object.__setattr__(self, "tokens", int(self.tokens or 0))
        if self.micro_usd is not None:
            object.__setattr__(self, "micro_usd", int(self.micro_usd))
        object.__setattr__(self, "details", _details(self.details))
        if self.headline_included and self.role not in {
            AccountingRole.ADDITIVE,
            AccountingRole.ADJUSTMENT,
        }:
            raise ValueError("headline rows must be additive or adjustment rows")
        if self.role is AccountingRole.ADDITIVE and self.tokens < 0:
            raise ValueError("additive tokens cannot be negative")
        if self.role is AccountingRole.ADJUSTMENT and self.tokens > 0:
            raise ValueError("adjustment tokens cannot be positive")

    def payload(self) -> dict[str, Any]:
        out = asdict(self)
        out["tier"] = self.tier.value
        out["role"] = self.role.value
        out["evidence_source"] = self.evidence_source.value
        out["details"] = dict(self.details)
        return out


def aggregate_contributions(values: Iterable[ValueContribution | Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, bool], dict[str, Any]] = {}
    for raw in values:
        item = raw.payload() if isinstance(raw, ValueContribution) else dict(raw)
        key = (
            _name(item.get("source")),
            str(item.get("tier") or "estimated"),
            str(item.get("role") or "explanatory"),
            str(item.get("evidence_source") or "local_observation"),
            bool(item.get("headline_included", False)),
        )
        row = grouped.setdefault(
            key,
            {"source": key[0], "tier": key[1], "role": key[2],
             "evidence_source": key[3], "headline_included": key[4],
             "events": 0, "tokens": 0, "micro_usd": 0, "priced_events": 0},
        )
        row["events"] += 1
        try:
            row["tokens"] += int(item.get("tokens", 0) or 0)
        except (TypeError, ValueError, OverflowError):
            pass
        if item.get("micro_usd") is not None:
            try:
                row["micro_usd"] += int(item["micro_usd"])
                row["priced_events"] += 1
            except (TypeError, ValueError, OverflowError):
                pass
    return sorted(grouped.values(), key=lambda row: (-abs(int(row["tokens"])), str(row["source"])))


@dataclass(slots=True)
class AttributionState:
    request_id: str
    lifecycle: str = "admitted"
    contributions: list[ValueContribution] = field(default_factory=list)
    extra_provider_calls: int = 0
    extra_provider_tokens: int = 0
    extra_provider_cost_micro_usd: int = 0
    extra_provider_priced_calls: int = 0
    finalized: bool = False
    lock: threading.RLock = field(default_factory=threading.RLock)

    def add(self, item: ValueContribution, *, replace_headline: bool = False) -> bool:
        with self.lock:
            if self.finalized:
                return False
            if replace_headline:
                self.contributions[:] = [
                    old for old in self.contributions
                    if not (old.source == item.source and old.headline_included)
                ]
            if len(self.contributions) >= _MAX_ITEMS:
                return False
            self.contributions.append(item)
            return True


# Explicit numerical contributions may be aggregated by their caller. No
# observer, implicit context, global request map, or receipt history is retained.
def remember_active(*args: Any, **kwargs: Any) -> None:
    pass

forget_active = remember_active
remember_receipt_meta = remember_active
clear_attribution_state = remember_active
install_session_value = remember_active

def active_state(*args: Any, **kwargs: Any) -> None:
    return None

def receipt_meta(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {}

def record_internal(*args: Any, **kwargs: Any) -> bool:
    return False

record_value_contribution = record_internal
record_tool_schema_deferral = record_internal

def set_canonical_context_delta(state: AttributionState, tokens: int) -> None:
    # This operation acts on the explicit caller-owned object only.
    state.add(ValueContribution("context_optimization", ValueTier.MEASURED,
              AccountingRole.ADDITIVE, max(0, int(tokens)), headline_included=True),
              replace_headline=True)

def _record_session_receipt(*args: Any, **kwargs: Any) -> bool:
    return False

_record_with_session = _record_session_receipt

def _session_rollup(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {"status": "removed", "measurement_available": False}

_snapshot_with_session = _session_rollup
_reset_session_state_for_tests = remember_active
