"""The primary retired proxy entry points must reject without network or files."""
import importlib
import socket

import pytest

from entroly.proxy import (
    PromptCompilerProxy,
    ProviderProxyRemovedError,
    create_proxy_app,
)


def test_main_proxy_cannot_construct_or_connect(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    def forbidden(*args, **kwargs):
        pytest.fail("retired proxy attempted a network connection")
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    with pytest.raises(ProviderProxyRemovedError):
        PromptCompilerProxy(object(), config=object())
    with pytest.raises(ProviderProxyRemovedError):
        create_proxy_app(object(), config=object())
    from entroly.container_proxy import main
    with pytest.raises(ProviderProxyRemovedError):
        main()
    from entroly.compression_proxy_live import install_live_compression_proxy
    monkeypatch.setenv("ENTROLY_COMPRESSION_PROXY_MODE", "elc")
    with pytest.raises(ProviderProxyRemovedError):
        install_live_compression_proxy()
    assert list(tmp_path.iterdir()) == []


def test_proxy_import_does_not_install_transport_wrappers():
    import entroly.proxy as proxy
    import entroly.compression_proxy_live as live
    before = proxy.create_proxy_app
    importlib.reload(live)
    assert proxy.create_proxy_app is before
