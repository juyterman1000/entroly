"""Explicit gateway result data; no live request observer."""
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
class GatewayShadowTicket:
    run_id: str
    attempt_id: str
    plan_id: str
    request_correlation: str
    source_provider: str
    source_model: str
    planned_provider: str
    planned_model: str
    route_reason: str
    boundary: str
    streaming: bool
    excluded_targets: int
    cross_provider_excluded: int
    planning_ms: float
    started_at: float


@dataclass(frozen=True, slots=True)
class GatewayShadowRecord:
    schema_version: str
    run_id: str
    attempt_id: str
    plan_id: str
    request_correlation: str
    source_provider: str
    source_model: str
    planned_provider: str
    planned_model: str
    route_reason: str
    boundary: str
    authoritative_path: str
    streaming: bool
    excluded_targets: int
    cross_provider_excluded: int
    planning_ms: float
    proxy_admission_ms: float
    response_status: int | None
    outcome: str
    observed_at: float


class GatewayShadowObserver:
    def __init__(self, *args: Any, **kwargs: Any):
        pass
    observe_request = _removed
    complete = _removed
    skip = _removed
    fail = _removed
    def snapshot(self) -> dict[str, Any]:
        return {"status": "removed", "measurement_available": False, "records": []}

_gateway_shadow_endpoint = _removed_async
_run_shadow_handle_proxy = _removed_async
_install_route = _removed
install_gateway_shadow = _removed
