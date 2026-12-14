"""Legacy transport imports cannot restore forwarding or inspect credentials."""
import importlib
import socket
import subprocess

import pytest
from entroly import proxy


def test_legacy_transport_adapters_do_not_patch_or_connect(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("retired adapter attempted network or process access")
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(subprocess, "run", deny)
    factory = proxy.create_proxy_app
    cls_init = proxy.PromptCompilerProxy.__init__
    for name in ("proxy_transport_safe", "proxy_transport_final",
                 "proxy_control_plane_safe", "proxy_access_security",
                 "copilot_subscription_transport"):
        importlib.reload(importlib.import_module("entroly." + name))
    assert proxy.create_proxy_app is factory
    assert proxy.PromptCompilerProxy.__init__ is cls_init
    from entroly.proxy_transport_safe import BoundedAsyncClient
    from entroly.proxy_transport_final import BoundedAsyncClient as FinalClient
    for client in (BoundedAsyncClient, FinalClient):
        with pytest.raises(proxy.ProviderProxyRemovedError):
            client()
    from entroly.copilot_subscription_transport import CopilotTokenManager, CopilotSubscriptionAuthError
    with pytest.raises(CopilotSubscriptionAuthError):
        CopilotTokenManager()
    with pytest.raises(proxy.ProviderProxyRemovedError):
        factory(object())
