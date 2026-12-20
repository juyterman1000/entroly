"""WITNESS needs evidence; the user's question is not evidence.

With context injection off (the default), the proxy checked each answer
against the latest user message alone. Driving real Claude Code through the
proxy, every response came back "flagged" (3 of 3) and the conformal cascade
marked every request "would_escalate" -- so active escalation would have sent
every request to a more expensive model.
"""

from __future__ import annotations

import asyncio

import httpx
import pytest

from entroly.proxy import create_proxy_app
from entroly.proxy_config import ProxyConfig

ANSWER = "The send logic lives in httpx/_client.py, in Client.send, with 5 retries."


def _anthropic_reply(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "application/json"},
        json={
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [{"type": "text", "text": ANSWER}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 40, "output_tokens": 20},
        },
    )


@pytest.fixture()
def app(tmp_path, monkeypatch):
    from entroly.engine import EntrolyEngine

    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ENTROLY_SOURCE", str(tmp_path))
    monkeypatch.setenv("ENTROLY_NO_SELF_HEAL", "1")
    monkeypatch.delenv("ENTROLY_CONTEXT_INJECTION", raising=False)
    application = create_proxy_app(
        EntrolyEngine(), ProxyConfig(), start_dashboard=False, start_autotune=False
    )
    application.state.proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(_anthropic_reply))
    return application


def _call(app, method, path, **kwargs):
    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://localhost:9377"
        ) as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(run())


def test_answers_are_not_graded_without_injected_context(app) -> None:
    body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "Where is the send logic in this project?"}],
    }
    response = _call(
        app,
        "POST",
        "/v1/messages",
        json=body,
        headers={"x-api-key": "k", "anthropic-version": "2023-06-01"},
    )
    assert response.status_code == 200
    assert response.json()["content"][0]["text"] == ANSWER
    assert response.headers["x-entroly-context-injection"] == "off"
    assert response.headers["x-entroly-witness"] == "no-context"

    stats = _call(app, "GET", "/stats").json()
    assert stats["witness"]["checked"] == 0
    assert stats["witness"]["flagged_claims"] == 0
    assert (stats.get("conformal_cascade") or {}).get("total", 0) == 0
