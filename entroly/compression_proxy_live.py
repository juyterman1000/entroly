"""Compatibility boundary for the retired live HTTP compression installer.

Pure compression is available via the explicit local compression APIs. Importing
this module never installs request interception or imports transport modules.
"""
from .proxy import ProviderProxyRemovedError


def install_live_compression_proxy() -> bool:
    raise ProviderProxyRemovedError("Live provider interception has been removed")


def reset_live_compression_proxy() -> None:
    """No interceptor exists to reset."""


__all__ = ["install_live_compression_proxy", "reset_live_compression_proxy"]
