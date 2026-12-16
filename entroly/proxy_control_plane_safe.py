"""Retired provider transport compatibility. No network clients or hooks."""
from __future__ import annotations
from typing import Any
from .proxy import ProviderProxyRemovedError

def _removed(*args: Any, **kwargs: Any) -> Any:
    raise ProviderProxyRemovedError("Provider transport has been removed")

async def _removed_async(*args: Any, **kwargs: Any) -> Any:
    raise ProviderProxyRemovedError("Provider transport has been removed")

_secure_catch_all = _removed_async
_secure_sidecar_guard = _removed

def _direct_local_sidecar_request(*args: Any, **kwargs: Any) -> bool:
    return False

_sidecar_token_valid = _direct_local_sidecar_request
