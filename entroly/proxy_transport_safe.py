"""Retired provider transport compatibility. No network clients or hooks."""
from __future__ import annotations
from typing import Any
from .proxy import ProviderProxyRemovedError

from .proxy import _CircuitBreaker as CircuitBreaker, _parse_retry_after as _safe_retry_after

def _removed(*args: Any, **kwargs: Any) -> Any:
    raise ProviderProxyRemovedError("Provider transport has been removed")

async def _removed_async(*args: Any, **kwargs: Any) -> Any:
    raise ProviderProxyRemovedError("Provider transport has been removed")

class BoundedAsyncClient:
    def __init__(self, *args: Any, **kwargs: Any):
        _removed()

_safe_http_client_kwargs = _removed
_safe_target_url = _removed
_sanitize_proxy_config = _removed
_safe_build_headers = _removed
_safe_resolve_target = _removed
_safe_proxy_init = _removed
_safe_config_from_env = _removed
_validate_upstream_base = _removed
_validate_relative_provider_path = _removed
_read_request_body_bounded = _removed_async
_safe_handle_proxy = _removed_async
_safe_warmup_connection = _removed_async
_safe_startup = _removed_async
_safe_ensure_client = _removed_async
_safe_forward_response = _removed_async
_safe_stream_response = _removed_async
