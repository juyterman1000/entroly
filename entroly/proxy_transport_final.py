"""Retired provider transport compatibility. No network clients or hooks."""
from __future__ import annotations
from typing import Any
from .proxy import ProviderProxyRemovedError

from .proxy_transport_safe import BoundedAsyncClient

def _removed(*args: Any, **kwargs: Any) -> Any:
    raise ProviderProxyRemovedError("Provider transport has been removed")

async def _removed_async(*args: Any, **kwargs: Any) -> Any:
    raise ProviderProxyRemovedError("Provider transport has been removed")

_safe_build_headers = _removed
_safe_http_client_kwargs = _removed
_safe_target_url = _removed
_bounded_stream_response = _removed_async

async def _bounded_stream_iterator(*args: Any, **kwargs: Any):
    _removed()
    if False:  # Preserve async-generator calling convention without accepting input.
        yield b""
