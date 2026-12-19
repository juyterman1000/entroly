"""Entroly's own loopback services are reached without the user's HTTP proxy.

With HTTP_PROXY/HTTPS_PROXY set and NO_PROXY not naming localhost, urllib sent
`entroly status`'s http://127.0.0.1:9377/health probe to that proxy. The proxy
cannot reach this machine's loopback, so a running Entroly proxy was reported
as "not running", and the local request went to a third party.
"""

from __future__ import annotations

import http.server
import json
import socket
import threading

import pytest

import entroly.cli as cli
from entroly.local_http import is_loopback_url, open_local


@pytest.fixture
def health_server():
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            body = json.dumps({"status": "ok", "service": "entroly-proxy"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def dead_proxy(monkeypatch):
    """Point every proxy variable at a port that refuses connections."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, url)
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    return url


def test_status_probe_reaches_local_proxy_despite_a_configured_http_proxy(health_server, dead_proxy):
    assert cli._is_entroly_proxy_running(health_server)


@pytest.mark.parametrize(
    ("url", "local"),
    [
        ("http://127.0.0.1:9377/health", True),
        ("http://localhost:9377/stats", True),
        ("http://[::1]:9377/stats", True),
        ("http://127.8.0.1/x", True),
        ("http://example.com/health", False),
        ("http://10.0.0.5:9377/health", False),
        ("http://localhost.example.com/", False),
    ],
)
def test_loopback_detection(url, local):
    assert is_loopback_url(url) is local


def test_open_local_refuses_a_network_destination():
    with pytest.raises(ValueError, match="only reaches this machine"):
        open_local("https://pypi.org/pypi/entroly/json", timeout=1)
