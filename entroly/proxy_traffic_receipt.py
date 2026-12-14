"""Explicit receipt data and digest verification only; no traffic collection."""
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

@dataclass(frozen=True, slots=True)
class TrafficReceipt:
    schema_version: str
    receipt_id: str
    request_correlation: str
    client: str
    provider: str
    requested_model: str
    executed_model: str
    original_context_tokens: int
    entroly_context_tokens: int
    tokens_avoided: int
    evidence_retained_pct: float | None
    evidence_retained_source: str
    recoverable: bool
    recovery_receipts: int
    warm_prefix_protected_tokens: int
    cache_hit: bool | None
    cache_read_tokens: int
    routing_decision: str
    routing_reason: str
    input_cost_micro_usd: int | None
    cache_benefit_micro_usd: int | None
    net_measured_saving_micro_usd: int | None
    money_source: str
    context_risk: str
    verification: str
    response_status: int | None
    streaming: bool
    latency_ms: float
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


class TrafficReceiptLedger:
    def __init__(self, *args: Any, **kwargs: Any):
        pass
    def register_request(self, *args: Any, **kwargs: Any) -> None:
        pass
    fail = register_request
    append = register_request
    def snapshot(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"status": "removed", "measurement_available": False, "receipts": []}

_ledger_for_proxy = _removed
_install_route = _removed
install_traffic_receipts = _removed
_run_traffic_handle_proxy = _removed_async
_traffic_forward_response = _removed_async
_traffic_stream_response = _removed_async
_TRAFFIC_HTML = ""
