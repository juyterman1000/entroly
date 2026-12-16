"""Preserve local provider accounting coverage after exporter removal."""
from types import SimpleNamespace

import pytest

@pytest.mark.parametrize("stream", [False, True])
def test_proxy_response_usage_reaches_transient_counters(tmp_path, monkeypatch, stream):
    import asyncio
    import json

    import httpx

    from entroly.proxy import create_proxy_app
    from entroly.proxy_config import ProxyConfig

    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path))
    monkeypatch.setenv("ENTROLY_SOURCE", str(tmp_path))
    monkeypatch.setenv("ENTROLY_USAGE_LEDGER", str(tmp_path / "usage.sqlite3"))
    monkeypatch.setenv("ENTROLY_VAULT_COUPLING", "0")
    app = create_proxy_app(SimpleNamespace(stats=lambda: {}), ProxyConfig(),
                           start_dashboard=False, start_autotune=False)
    payload = {"id": "resp_usage", "object": "response", "output": [], "status": "completed",
               "usage": {"input_tokens": 1000, "output_tokens": 25,
                         "input_tokens_details": {"cached_tokens": 800}}}

    def upstream(request):
        if stream:
            data = json.dumps({"type": "response.completed", "response": payload})
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=f"event: response.completed\ndata: {data}\n\n".encode())
        return httpx.Response(200, json=payload)

    async def run():
        proxy = app.state.proxy
        proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
                response = await client.post("/v1/responses", json={
                    "model": "gpt-6.2-sol", "input": "Hello", "stream": stream,
                })
                assert response.status_code == 200
            assert proxy._live_usage_requests == 1
            assert proxy._live_cache_read_tokens == 800
            assert proxy._live_uncached_input_tokens == 200
            assert not hasattr(proxy, "_usage_ledger")
            assert not (tmp_path / "usage.sqlite3").exists()
        finally:
            await proxy._client.aclose()

    asyncio.run(run())
