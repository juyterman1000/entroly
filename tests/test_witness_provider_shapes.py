from __future__ import annotations

import json

from entroly.proxy import PromptCompilerProxy, _extract_text_from_sse
from entroly.proxy_config import ProxyConfig


def _proxy() -> PromptCompilerProxy:
    return PromptCompilerProxy(object(), ProxyConfig(witness_mode="strict"))


def test_witness_openai_non_streaming_shape() -> None:
    proxy = _proxy()
    content = {
        "choices": [
            {"message": {"role": "assistant", "content": "Paris is the capital of Germany."}}
        ]
    }

    updated, headers = proxy._apply_witness_gateway(content, "The context mentions Berlin.")

    assert headers["X-Entroly-Witness"] == "flagged"
    assert updated["choices"][0]["message"]["content"] != "Paris is the capital of Germany."


def test_witness_openai_tool_call_response_is_left_alone() -> None:
    proxy = _proxy()
    content = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"type": "function", "function": {"name": "search", "arguments": "{}"}}],
                }
            }
        ]
    }

    updated, headers = proxy._apply_witness_gateway(content, "The context mentions Berlin.")

    assert updated == content
    assert headers["X-Entroly-Witness"] == "no-text"


def test_witness_openai_structured_output_shape_stays_valid_json() -> None:
    proxy = _proxy()
    structured = json.dumps({"answer": "Paris is the capital of Germany.", "confidence": 0.9})
    content = {"choices": [{"message": {"role": "assistant", "content": structured}}]}

    updated, headers = proxy._apply_witness_gateway(content, "The context mentions Berlin.")

    assert json.loads(updated["choices"][0]["message"]["content"])["answer"] == "Paris is the capital of Germany."
    assert headers["X-Entroly-Witness-Rewrite-Skipped"] == "structured-output"


def test_witness_anthropic_non_streaming_shape() -> None:
    proxy = _proxy()
    content = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Paris is the capital of Germany."}],
    }

    updated, headers = proxy._apply_witness_gateway(content, "The context mentions Berlin.")

    assert headers["X-Entroly-Witness"] == "flagged"
    assert updated["content"][0]["text"] != "Paris is the capital of Germany."


def test_witness_gemini_non_streaming_shape() -> None:
    proxy = _proxy()
    content = {
        "candidates": [
            {"content": {"parts": [{"text": "Paris is the capital of Germany."}]}}
        ]
    }

    updated, headers = proxy._apply_witness_gateway(content, "The context mentions Berlin.")

    assert headers["X-Entroly-Witness"] == "flagged"
    assert updated["candidates"][0]["content"]["parts"][0]["text"] != "Paris is the capital of Germany."


def test_witness_gemini_rewrite_skips_function_call_part() -> None:
    proxy = _proxy()
    content = {"candidates": [{"content": {"parts": [
        {"functionCall": {"name": "lookup", "args": {}}},
        {"text": "Paris is the capital of Germany."},
    ]}}]}

    changed = proxy._replace_response_text(content, "[removed]")

    parts = content["candidates"][0]["content"]["parts"]
    assert changed is True
    assert parts[0] == {"functionCall": {"name": "lookup", "args": {}}}
    assert parts[1]["text"] == "[removed]"


def test_witness_rewrite_with_several_text_slots_changes_nothing() -> None:
    proxy = _proxy()
    content = {"content": [
        {"type": "text", "text": "Alpha."},
        {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {}},
        {"type": "text", "text": "Beta."},
    ]}
    original = json.loads(json.dumps(content))
    rewritten = proxy._extract_response_text(content).replace("Beta.", "[removed]")

    assert proxy._replace_response_text(content, rewritten) is False
    assert content == original


def test_witness_streaming_shapes_are_parseable_for_each_provider() -> None:
    proxy = _proxy()
    for provider in ("openai", "anthropic", "gemini"):
        sse = proxy._format_witness_sse(provider, {"model": "test-model"}, "Verified text.")
        assert _extract_text_from_sse(sse) == "Verified text."



def _buffered(proxy, provider: str, raw: bytes):
    import asyncio

    import httpx

    proxy._enable_passive_feedback = False
    proxy._eicv_enabled = False
    proxy._ece = None

    def respond(_request):
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=raw
        )

    async def run():
        proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        try:
            response = await proxy._buffered_witness_stream_response(
                "https://example.test/v1/messages",
                {},
                {"model": "m", "messages": []},
                witness_context="The context mentions Berlin.",
                provider=provider,
            )
            return response, b"".join([c async for c in response.body_iterator])
        finally:
            await proxy._client.aclose()

    return asyncio.run(run())


def test_witness_buffered_stream_keeps_anthropic_tool_use() -> None:
    def event(name, data):
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    raw = "".join([
        event("message_start", {"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
            "content": [], "stop_reason": None,
            "usage": {"input_tokens": 1, "output_tokens": 0}}}),
        event("content_block_start", {"type": "content_block_start", "index": 0,
              "content_block": {"type": "text", "text": ""}}),
        event("content_block_delta", {"type": "content_block_delta", "index": 0,
              "delta": {"type": "text_delta", "text": "Paris is the capital of Germany."}}),
        event("content_block_stop", {"type": "content_block_stop", "index": 0}),
        event("content_block_start", {"type": "content_block_start", "index": 1,
              "content_block": {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {}}}),
        event("content_block_stop", {"type": "content_block_stop", "index": 1}),
        event("message_delta", {"type": "message_delta",
              "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 3}}),
        event("message_stop", {"type": "message_stop"}),
    ]).encode()

    response, out = _buffered(_proxy(), "anthropic", raw)

    assert out == raw
    assert response.headers["X-Entroly-Witness-Rewrite-Skipped"] == "tool-calls"


def test_witness_buffered_stream_keeps_openai_tool_calls() -> None:
    chunks = [
        {"choices": [{"index": 0, "delta": {"role": "assistant",
                      "content": "Paris is the capital of Germany."}}]},
        {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "c1",
                      "type": "function", "function": {"name": "search", "arguments": "{}"}}]}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
    ]
    raw = ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()

    response, out = _buffered(_proxy(), "openai", raw)

    assert out == raw
    assert response.headers["X-Entroly-Witness-Rewrite-Skipped"] == "tool-calls"
