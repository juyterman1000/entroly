import asyncio
import copy
import json
from types import SimpleNamespace

import httpx
import pytest

from entroly.proxy_config import ProxyConfig
from entroly.responses_cache import relocate_instructions


def request_body():
    return {
        "model": "gpt-6.2-sol",
        "instructions": "Keep Unicode and whitespace exactly.\n Ω  \n",
        "input": [{"role": "user", "content": "Hello"}],
        "store": False,
        "prompt_cache_key": "stable-key",
        "reasoning": {"effort": "low"},
        "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}],
    }


@pytest.mark.parametrize("input_value", ["Hello", [{"role": "user", "content": "Hello"}], []])
def test_instruction_bytes_order_and_other_fields_are_preserved(input_value):
    body = request_body()
    body["input"] = input_value
    original = copy.deepcopy(body)
    result, status = relocate_instructions(body, "https://api.openai.com")
    assert status == "applied"
    assert body == original
    assert "instructions" not in result
    assert result["input"][0]["content"].encode() == body["instructions"].encode()
    assert result["input"][0]["role"] == "developer"
    for key in ("store", "prompt_cache_key", "reasoning", "tools", "model"):
        assert result[key] == body[key]
    assert relocate_instructions(result, "https://api.openai.com")[0] == result


@pytest.mark.parametrize("field", ["previous_response_id", "conversation", "prompt"])
def test_stateful_requests_are_skipped(field):
    body = {**request_body(), field: "opaque"}
    result, status = relocate_instructions(body, "https://api.openai.com")
    assert result is body and status == "skipped-stateful"


@pytest.mark.parametrize("field", ["previous_response_id", "conversation", "prompt"])
def test_null_optional_state_fields_do_not_create_a_continuation(field):
    body = {**request_body(), field: None}
    updated, status = relocate_instructions(body, "https://api.openai.com")
    assert status == "applied"
    assert updated[field] is None


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "gpt-6.2-sol-other", "gpt-4o"])
def test_unaffected_models_are_skipped(model):
    body = {**request_body(), "model": model}
    assert relocate_instructions(body, "https://api.openai.com") == (body, "skipped-model")


def test_custom_upstream_and_system_priority_are_skipped():
    body = request_body()
    assert relocate_instructions(body, "https://compatible.example")[1] == "skipped-upstream"
    body["input"].insert(0, {"role": "system", "content": "Higher priority"})
    assert relocate_instructions(body, "https://api.openai.com")[1] == "skipped-system-message"


def test_additional_tools_stays_before_the_developer_message():
    body = request_body()
    declaration = {"type": "additional_tools", "tools": []}
    body["input"].insert(0, declaration)
    updated, status = relocate_instructions(body, "https://api.openai.com")
    assert status == "applied"
    assert updated["input"][0] == declaration
    assert updated["input"][1]["role"] == "developer"


@pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol-2026-11-29"])
def test_affected_model_names_and_mixed_input_are_preserved(model):
    body = request_body()
    body["model"] = model
    body["input"] = [
        {"role": "developer", "content": "Additional instruction"},
        {"role": "user", "content": [{"type": "input_image", "image_url": "https://example.test/image.png"}]},
        {"type": "function_call_output", "call_id": "call_x", "output": "result"},
    ]
    result, status = relocate_instructions(body, "https://api.openai.com")
    assert status == "applied"
    assert result["input"][1:] == body["input"]


@pytest.mark.parametrize("patch,status", [
    ({"instructions": 42}, "skipped-instructions"),
    ({"input": 42}, "skipped-input"),
])
def test_unsupported_shapes_are_skipped(patch, status):
    body = {**request_body(), **patch}
    assert relocate_instructions(body, "https://api.openai.com") == (body, status)


def test_environment_setting_is_explicit(monkeypatch):
    monkeypatch.delenv("ENTROLY_RESPONSES_INSTRUCTIONS_CACHE_WORKAROUND", raising=False)
    assert not ProxyConfig.from_env().responses_instructions_cache_workaround
    monkeypatch.setenv("ENTROLY_RESPONSES_INSTRUCTIONS_CACHE_WORKAROUND", "1")
    assert ProxyConfig.from_env().responses_instructions_cache_workaround


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("enabled,bypass", [(False, False), (True, False), (True, True)])
def test_responses_entrypoint_forwards_the_selected_shape(tmp_path, monkeypatch, stream, enabled, bypass):
    monkeypatch.setenv("ENTROLY_SOURCE", str(tmp_path))
    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ENTROLY_AIR_GAP", "1")
    monkeypatch.setenv("ENTROLY_DISABLE_TELEMETRY", "1")
    monkeypatch.setenv("ENTROLY_VAULT_COUPLING", "0")
    monkeypatch.setenv("ENTROLY_BYPASS", "1" if bypass else "0")
    from entroly.proxy import create_proxy_app
    app = create_proxy_app(
        SimpleNamespace(stats=lambda: {}),
        ProxyConfig(responses_instructions_cache_workaround=enabled),
        start_dashboard=False, start_autotune=False,
    )
    seen = []
    result = {
        "id": "resp_test", "object": "response", "status": "completed", "output": [],
        "usage": {"input_tokens": 100, "output_tokens": 1, "input_tokens_details": {"cached_tokens": 0}},
    }

    def upstream(request):
        seen.append(json.loads(request.content))
        if stream:
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content=f"event: response.completed\ndata: {json.dumps({'type': 'response.completed', 'response': result})}\n\n".encode())
        return httpx.Response(200, json=result)

    async def run():
        proxy = app.state.proxy
        proxy._client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as client:
                return await client.post("/v1/responses", json={**request_body(), "stream": stream})
        finally:
            await proxy._client.aclose()

    response = asyncio.run(run())
    assert response.status_code == 200, response.text
    expected, _ = relocate_instructions(request_body(), "https://api.openai.com")
    forwarded = seen[0]
    if enabled and not bypass:
        assert response.headers["X-Entroly-Instructions-Cache-Workaround"] == "applied"
        assert "instructions" not in forwarded
        assert forwarded["input"] == expected["input"]
    else:
        assert forwarded["instructions"] == request_body()["instructions"]
        assert forwarded["input"] == request_body()["input"]
