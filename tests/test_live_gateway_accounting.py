from __future__ import annotations

import asyncio
import json

import httpx

from entroly.proxy import PromptCompilerProxy
from entroly.proxy_config import ProxyConfig
from entroly.usage_ledger import (
    TokenUsage,
    UsagePricing,
    UsagePricingCatalog,
)


def _catalog(*, include_recommended: bool = True) -> UsagePricingCatalog:
    models: dict[str, dict[str, float]] = {
        "openai:gpt-current": {
            "input_per_million": 10.0,
            "output_per_million": 2.0,
            "cache_read_per_million": 0.1,
            "cache_write_per_million": 10.0,
        }
    }
    if include_recommended:
        models["openai:gpt-cheap"] = {
            "input_per_million": 1.0,
            "output_per_million": 1.0,
            "cache_read_per_million": 0.05,
            "cache_write_per_million": 1.0,
        }
    return UsagePricingCatalog.from_mapping(
        {"source": "test-catalog-v1", "models": models}
    )


def _proxy() -> PromptCompilerProxy:
    proxy = PromptCompilerProxy(object(), ProxyConfig())
    proxy._witness_enabled = False
    proxy._witness_analyzer = None
    proxy._enable_passive_feedback = False
    proxy._pricing_catalog = _catalog()
    return proxy


def test_live_json_forward_records_usage_and_cache_observation() -> None:
    async def run() -> None:
        async def upstream(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "id": "response-1",
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 7,
                        "prompt_tokens_details": {"cached_tokens": 80},
                    },
                },
            )

        proxy = _proxy()
        proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        body = {
            "model": "gpt-current",
            "messages": [
                {"role": "system", "content": "stable policy"},
                {"role": "user", "content": "answer this"},
            ],
        }
        try:
            response = await proxy._forward_response(
                "https://provider.example/v1/chat/completions",
                {},
                body,
                provider="openai",
                request_id="request-json",
            )
            assert response.status_code == 200
            assert proxy._live_usage_requests == 1
            assert proxy._live_uncached_input_tokens == 20
            assert proxy._live_cache_read_tokens == 80
            assert proxy._live_output_tokens == 7
        finally:
            await proxy._client.aclose()

    asyncio.run(run())


def test_live_sse_forward_records_terminal_usage_without_rewriting_bytes() -> None:
    async def run() -> None:
        transcript = (
            b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            b'data: {"usage":{"prompt_tokens":120,"completion_tokens":9,'
            b'"prompt_tokens_details":{"cached_tokens":100}}}\n\n'
            b"data: [DONE]\n\n"
        )

        async def upstream(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=transcript,
            )

        proxy = _proxy()
        proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        body = {
            "model": "gpt-current",
            "stream": True,
            "messages": [
                {"role": "system", "content": "stable policy"},
                {"role": "user", "content": "stream this"},
            ],
        }
        try:
            response = await proxy._stream_response(
                "https://provider.example/v1/chat/completions",
                {},
                body,
                provider="openai",
                request_id="request-stream",
            )
            forwarded = b"".join(
                [chunk async for chunk in response.body_iterator]
            )
            assert forwarded == transcript
            assert proxy._live_usage_requests == 1
            assert proxy._live_cache_read_tokens == 100
            assert proxy._live_output_tokens == 9
        finally:
            await proxy._client.aclose()

    asyncio.run(run())


def test_buffered_witness_stream_ignores_invalid_max_bytes(monkeypatch) -> None:
    async def run() -> None:
        monkeypatch.setenv("ENTROLY_WITNESS_STREAM_MAX_BYTES", "not-an-int")
        transcript = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'

        async def upstream(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=transcript,
            )

        proxy = _proxy()
        proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        try:
            response = await proxy._buffered_witness_stream_response(
                "https://provider.example/v1/chat/completions",
                {},
                {"model": "gpt-current", "messages": []},
                provider="openai",
                request_id="request-buffered-invalid-cap",
            )
            forwarded = b"".join([chunk async for chunk in response.body_iterator])

            assert response.status_code == 200
            assert response.headers["X-Entroly-Witness"] == "no-text"
            assert forwarded == transcript
        finally:
            await proxy._client.aclose()

    asyncio.run(run())


def test_cache_economics_keep_a_large_warm_prefix_on_current_model() -> None:
    proxy = _proxy()
    body = {
        "model": "gpt-current",
        "messages": [
            {"role": "system", "content": "policy " * 60_000},
            {"role": "user", "content": "continue"},
        ],
    }
    conversation_id = proxy._routing_conversation_id(body, "openai")
    proxy._cache_router.observe(
        conversation_id,
        model="gpt-current",
        provider="openai",
        prefix_hash=proxy._cache_prefix_hash(body, "openai"),
        cached_prefix_tokens=100_000,
        cache_hit=True,
    )

    allowed, reason = proxy._cache_economics_allow_ravs(
        body=body,
        provider="openai",
        current_model="gpt-current",
        recommended_model="gpt-cheap",
        user_message="continue",
        risk="standard",
    )

    assert not allowed
    assert reason == "stay:warm_cache_economics"
    assert proxy._cache_route_stays == 1


def test_cache_economics_switch_when_cold_model_is_materially_cheaper() -> None:
    proxy = _proxy()
    body = {
        "model": "gpt-current",
        "messages": [
            {"role": "system", "content": "policy " * 60_000},
            {"role": "user", "content": "continue"},
        ],
    }

    allowed, reason = proxy._cache_economics_allow_ravs(
        body=body,
        provider="openai",
        current_model="gpt-current",
        recommended_model="gpt-cheap",
        user_message="continue",
        risk="standard",
    )

    assert allowed
    assert reason == "switch:projected_savings"
    assert proxy._cache_route_switches == 1


def test_cache_economics_fail_closed_when_catalog_is_incomplete() -> None:
    proxy = _proxy()
    proxy._pricing_catalog = _catalog(include_recommended=False)
    body = {
        "model": "gpt-current",
        "messages": [{"role": "user", "content": "continue"}],
    }

    allowed, reason = proxy._cache_economics_allow_ravs(
        body=body,
        provider="openai",
        current_model="gpt-current",
        recommended_model="gpt-cheap",
        user_message="continue",
        risk="standard",
    )

    assert not allowed
    assert reason == "stay:missing_pricing"
    assert proxy._cache_route_blocked_unpriced == 1


def test_url_embedded_model_routing_updates_gemini_target_only() -> None:
    gemini = PromptCompilerProxy._route_target_url(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-1.5-pro:streamGenerateContent?alt=sse",
        "gemini",
        "gemini-2.0-flash",
    )
    openai = PromptCompilerProxy._route_target_url(
        "https://api.openai.com/v1/chat/completions",
        "openai",
        "gpt-cheap",
    )

    assert "/models/gemini-2.0-flash:streamGenerateContent" in gemini
    assert openai == "https://api.openai.com/v1/chat/completions"


def test_url_embedded_model_routing_rejects_path_injection() -> None:
    try:
        PromptCompilerProxy._route_target_url(
            "https://provider.example/v1beta/models/current:generateContent",
            "gemini",
            "../attacker",
        )
    except ValueError as exc:
        assert "invalid URL-embedded model identifier" in str(exc)
    else:
        raise AssertionError("unsafe model identifier was accepted")


def test_usage_attribution_headers_require_explicit_trust() -> None:
    proxy = _proxy()
    headers = {
        "x-entroly-team": "platform",
        "x-entroly-project": "gateway/v2",
        "x-entroly-tool": "coding-agent",
    }

    assert proxy._usage_dimensions(headers) == {}
    proxy._trust_usage_headers = True
    assert proxy._usage_dimensions(headers) == {
        "team": "platform",
        "project": "gateway/v2",
        "tool": "coding-agent",
    }
    headers["x-entroly-team"] = "../invalid team"
    assert "team" not in proxy._usage_dimensions(headers)

