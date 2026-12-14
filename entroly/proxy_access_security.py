"""Retired provider transport compatibility. No network clients or hooks."""
from __future__ import annotations
from typing import Any
from .proxy import ProviderProxyRemovedError

from .proxy import create_proxy_app

class RemoteProxyAccessMiddleware:
    def __init__(self, *args: Any, **kwargs: Any):
        raise ProviderProxyRemovedError("Provider proxy middleware has been removed")
