"""Explicit routing data and digest helpers; no live routing or observation."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping
import hashlib
import json
import time
from .proxy import ProviderProxyRemovedError

def _removed(*args: Any, **kwargs: Any) -> Any:
    raise ProviderProxyRemovedError("Live provider observation and routing have been removed")

async def _removed_async(*args: Any, **kwargs: Any) -> Any:
    _removed()

def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")

class RoutingAuthorityDenied(RuntimeError):
    pass

@dataclass(slots=True)
class RoutingRequestContext:
    proxy: Any
    run_id: str
    request_correlation: str
    path: str
    headers: Mapping[str, str]
    mode: str
    require_pricing: bool
    emit_headers: bool
    started_at: float = field(default_factory=time.perf_counter)
    proposal_count: int = 0
    mutation_count: int = 0
    source_provider: str = ""
    source_model: str = ""
    proposed_provider: str = ""
    proposed_model: str = ""
    executed_provider: str = ""
    executed_model: str = ""
    decision: str = "no_proposal"
    reason: str = ""
    conflict_reason: str = ""
    required_capabilities: tuple[str, ...] = ()
    source_pricing: str = ""
    target_pricing: str = ""
    estimated_source_micro_usd: int | None = None
    estimated_target_micro_usd: int | None = None
    source_model_receipt: str = ""
    target_model_receipt: str = ""
    target_model_trust: str = ""
    gateway_plan_id: str = ""
    gateway_route_reason: str = ""
    gateway_redaction_changed: bool = False
    escalation_mode: str = "observe"


@dataclass(frozen=True, slots=True)
class RoutingAuthorityReceipt:
    schema_version: str
    run_id: str
    request_correlation: str
    mode: str
    proposer: str
    source_provider: str
    source_model: str
    proposed_provider: str
    proposed_model: str
    executed_provider: str
    executed_model: str
    decision: str
    reason: str
    conflict_reason: str
    required_capabilities: tuple[str, ...]
    source_pricing: str
    target_pricing: str
    estimated_source_micro_usd: int | None
    estimated_target_micro_usd: int | None
    source_model_receipt: str
    target_model_receipt: str
    target_model_trust: str
    gateway_plan_id: str
    gateway_route_reason: str
    gateway_redaction_changed: bool
    escalation_mode: str
    mutation_count: int
    response_status: int | None
    outcome: str
    elapsed_ms: float
    observed_at: float
    receipt_digest: str

    def payload(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("receipt_digest", None)
        return value

    def verify(self) -> bool:
        return (
            hashlib.sha256(_canonical_json(self.payload())).hexdigest()
            == self.receipt_digest
        )


class RoutingAuthorityLedger:
    def __init__(self, *args: Any, **kwargs: Any):
        pass
    def snapshot(self) -> dict[str, Any]:
        return {"status": "removed", "measurement_available": False}
    register_request = _removed
    register_proposal = _removed
    register_conflict = _removed
    register_failure = _removed
    complete = _removed

class RoutingAuthorityCoordinator:
    def __init__(self, *args: Any, **kwargs: Any):
        _removed()
    authorize = _removed

_coordinated_apply_target_same_provider = _removed
_ledger_for_proxy = _removed
_coordinator_for_proxy = _removed
_install_route = _removed
_run_authority_handle_proxy = _removed_async
install_routing_authority = _removed
