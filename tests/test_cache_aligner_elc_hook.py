"""Importing the cache adapter must never install a retired live proxy."""
from __future__ import annotations

import importlib

import pytest


@pytest.mark.parametrize("enabled", [True, False])
def test_cache_aligner_never_installs_live_interceptor(monkeypatch, enabled):
    from entroly import proxy_transform
    from entroly import compression_proxy_live

    original = proxy_transform.compress_tool_messages

    def forbidden(*args, **kwargs):
        pytest.fail("attempted to install retired live proxy")

    monkeypatch.setattr(compression_proxy_live, "install_live_compression_proxy", forbidden)
    if enabled:
        monkeypatch.setenv("ENTROLY_COMPRESSION_PROXY_MODE", "elc")
    else:
        monkeypatch.delenv("ENTROLY_COMPRESSION_PROXY_MODE", raising=False)
    import entroly.cache_aligner as cache_aligner

    importlib.reload(cache_aligner)
    assert proxy_transform.compress_tool_messages is original
