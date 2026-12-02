from dataclasses import replace
from types import SimpleNamespace
import sys

import pytest

from entroly.provider_usage_otel import emit_provider_usage
from entroly.usage_ledger import TokenUsage, UsageEvent


@pytest.fixture
def meter(monkeypatch):
    records = []

    def counter(name, unit):
        return SimpleNamespace(add=lambda value, attrs: records.append((name, unit, value, attrs)))

    monkeypatch.setitem(sys.modules, "opentelemetry", SimpleNamespace(
        metrics=SimpleNamespace(get_meter=lambda name: SimpleNamespace(create_counter=counter)),
    ))
    monkeypatch.delenv("ENTROLY_AIR_GAP", raising=False)
    monkeypatch.delenv("ENTROLY_DISABLE_TELEMETRY", raising=False)
    return records


def event(**changes):
    return replace(UsageEvent(
        request_id="private-request", provider="anthropic", model="claude-test",
        usage=TokenUsage(uncached_input_tokens=100, cache_read_tokens=800,
                         cache_write_tokens=100, output_tokens=25),
        cost_micro_usd=2500, cache_savings_micro_usd=1000,
        project="/private/repo", conversation_id="private-conversation",
        team="private-team", tool="private-tool", metadata={"prompt": "private-content"},
    ), **changes)


def test_categories_and_catalog_cost_are_exported_without_private_dimensions(meter):
    emit_provider_usage(event())
    values = {name: value for name, _, value, _ in meter}
    prefix = "gen_ai.client.inference.usage."
    assert values == {
        prefix + "input_tokens": 1000, prefix + "output_tokens": 25,
        prefix + "cache_read.input_tokens": 800, prefix + "cache_write.input_tokens": 100,
        "entroly.provider.requests": 1, "entroly.provider.cost": .0025,
    }
    assert "private-" not in repr(meter) and "/private/" not in repr(meter)
    for name, unit, _, attrs in meter:
        assert attrs["gen_ai.provider.name"] == "anthropic"
        assert attrs["gen_ai.operation.name"] == "chat"
        assert attrs["gen_ai.request.model"] == "claude-test"
        if name.startswith(prefix):
            assert unit == "{token}" and attrs["gen_ai.token.modality"] == "unknown"


def test_unknown_price_exports_coverage_without_zero_dollar_spend(meter):
    emit_provider_usage(event(pricing_source="unpriced:anthropic:claude-test", cost_micro_usd=0))
    assert not any(name == "entroly.provider.cost" for name, *_ in meter)
    request = next(row for row in meter if row[0] == "entroly.provider.requests")
    assert request[3]["entroly.pricing.status"] == "unpriced"


def test_zero_tokens_emit_no_token_contributions(meter):
    emit_provider_usage(event(usage=TokenUsage(), cost_micro_usd=0))
    assert not any(name.startswith("gen_ai.") for name, *_ in meter)


@pytest.mark.parametrize("flag", ["ENTROLY_AIR_GAP", "ENTROLY_DISABLE_TELEMETRY"])
def test_privacy_override_blocks_all_export(meter, monkeypatch, flag):
    monkeypatch.setenv(flag, "1")
    emit_provider_usage(event())
    assert meter == []


def test_sdk_failure_is_isolated_and_does_not_disable_future_events(meter, monkeypatch):
    module = sys.modules["opentelemetry"]
    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    emit_provider_usage(event())
    monkeypatch.setitem(sys.modules, "opentelemetry", module)
    emit_provider_usage(event(provider="gemini"), operation="generate_content")
    assert meter[0][3]["gen_ai.provider.name"] == "gcp.gemini"
    assert meter[0][3]["gen_ai.operation.name"] == "generate_content"


def test_broken_meter_does_not_interrupt_the_caller(meter, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("broken operator SDK")

    monkeypatch.setattr(sys.modules["opentelemetry"].metrics, "get_meter", fail)
    emit_provider_usage(event())
    assert meter == []


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("provider,path,operation", [
    ("openai", "/v1/responses", "chat"),
    ("openai", "/v1/chat/completions", "chat"),
    ("openai", "/v1/completions", "text_completion"),
    ("gemini", "/v1beta/models/gemini-test:generateContent", "generate_content"),
])
def test_proxy_exports_new_durable_events_once(tmp_path, monkeypatch, enabled, provider, path, operation):
    from entroly.proxy import PromptCompilerProxy
    from entroly.proxy_config import ProxyConfig

    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path))
    monkeypatch.setenv("ENTROLY_USAGE_LEDGER", str(tmp_path / "usage.sqlite3"))
    monkeypatch.setenv("ENTROLY_VAULT_COUPLING", "0")
    captured = []
    monkeypatch.setattr("entroly.provider_usage_otel.emit_provider_usage",
                        lambda value, **kwargs: captured.append((value, kwargs)))
    proxy = PromptCompilerProxy(SimpleNamespace(stats=lambda: {}), ProxyConfig(provider_usage_otel=enabled))
    try:
        for _ in range(2):
            proxy._record_provider_usage(body={"model": "gpt-test"}, provider=provider,
                                         request_id="same", usage=event().usage, streaming=False, path=path)
        assert len(captured) == int(enabled)
        if enabled:
            assert captured[0][1] == {"operation": operation}
        assert proxy._usage_ledger.count() == 1
        assert proxy._live_usage_requests == 1
    finally:
        proxy._usage_ledger.close()


def test_config_requires_explicit_opt_in(monkeypatch):
    from entroly.proxy_config import ProxyConfig

    monkeypatch.delenv("ENTROLY_PROVIDER_USAGE_OTEL", raising=False)
    assert not ProxyConfig.from_env().provider_usage_otel
    monkeypatch.setenv("ENTROLY_PROVIDER_USAGE_OTEL", "1")
    assert ProxyConfig.from_env().provider_usage_otel


def test_real_sdk_aggregates_cache_subsets_without_double_counting(monkeypatch):
    sdk = pytest.importorskip("opentelemetry.sdk.metrics")
    from opentelemetry import metrics
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader

    monkeypatch.delenv("ENTROLY_AIR_GAP", raising=False)
    monkeypatch.delenv("ENTROLY_DISABLE_TELEMETRY", raising=False)
    reader = InMemoryMetricReader()
    provider = sdk.MeterProvider(metric_readers=[reader])
    monkeypatch.setattr(metrics, "get_meter", provider.get_meter)
    try:
        emit_provider_usage(event())
        data = reader.get_metrics_data()
        values = {metric.name: metric.data.data_points[0].value
                  for resource in data.resource_metrics
                  for scope in resource.scope_metrics for metric in scope.metrics}
        prefix = "gen_ai.client.inference.usage."
        assert values[prefix + "input_tokens"] == 1000
        assert values[prefix + "cache_read.input_tokens"] == 800
        assert values[prefix + "cache_write.input_tokens"] == 100
        assert values["entroly.provider.cost"] == .0025
    finally:
        provider.shutdown()


def test_ledger_cache_read_share_includes_cache_writes():
    from entroly.usage_ledger import UsageLedger

    with UsageLedger() as ledger:
        ledger.record_usage(request_id="write-and-read", provider="anthropic", model="test",
                            usage=event().usage, pricing=None)
        assert ledger.summary()["cache_hit_token_ratio"] == .8


@pytest.mark.parametrize("stream", [False, True])
def test_proxy_response_usage_reaches_metrics_and_ledger(tmp_path, monkeypatch, meter, stream):
    import asyncio
    import json

    import httpx

    from entroly.proxy import create_proxy_app
    from entroly.proxy_config import ProxyConfig

    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path))
    monkeypatch.setenv("ENTROLY_SOURCE", str(tmp_path))
    monkeypatch.setenv("ENTROLY_USAGE_LEDGER", str(tmp_path / "usage.sqlite3"))
    monkeypatch.setenv("ENTROLY_VAULT_COUPLING", "0")
    app = create_proxy_app(SimpleNamespace(stats=lambda: {}), ProxyConfig(provider_usage_otel=True),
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
            summary = proxy._usage_ledger.summary()
            assert summary["requests"] == 1
            assert summary["cache_hit_token_ratio"] == .8
        finally:
            await proxy._client.aclose()
            proxy._usage_ledger.close()

    asyncio.run(run())
    values = {name: value for name, _, value, _ in meter}
    prefix = "gen_ai.client.inference.usage."
    assert values[prefix + "input_tokens"] == 1000
    assert values[prefix + "cache_read.input_tokens"] == 800
    assert values[prefix + "output_tokens"] == 25
    assert values["entroly.provider.requests"] == 1
    assert "entroly.provider.cost" not in values
