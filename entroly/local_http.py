"""HTTP requests to Entroly's own services on this machine.

``urllib.request.urlopen`` applies ``HTTP_PROXY`` / ``HTTPS_PROXY`` to every
URL, loopback included, unless ``NO_PROXY`` names the host. On a machine with
a corporate or VPN proxy configured, ``entroly status`` therefore sent its
``http://127.0.0.1:9377/health`` probe to that proxy, which cannot reach this
machine's loopback, and reported a running proxy as "not running" -- while
handing the request to a third party. A loopback address is never reached
through a proxy, so these requests skip proxy settings entirely.
"""

from __future__ import annotations

import ipaddress
import urllib.request
from typing import Any
from urllib.parse import urlsplit

_LOCAL_OPENER: urllib.request.OpenerDirector | None = None


def is_loopback_url(url: str) -> bool:
    """True when *url* names this machine: localhost or a loopback address."""
    host = (urlsplit(url).hostname or "").strip("[]").lower()
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def open_local(target: str | urllib.request.Request, *, timeout: float) -> Any:
    """Open a loopback URL without any configured HTTP proxy.

    Refuses a non-loopback URL, so a caller cannot use it to skip the user's
    proxy for a real network destination.
    """
    global _LOCAL_OPENER
    url = target.full_url if isinstance(target, urllib.request.Request) else str(target)
    if not is_loopback_url(url):
        raise ValueError(f"open_local only reaches this machine, not {url!r}")
    if _LOCAL_OPENER is None:
        _LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return _LOCAL_OPENER.open(target, timeout=timeout)
