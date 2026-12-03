"""Billable Gemini thinking usage, including split cumulative SSE frames."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from entroly.usage_ledger import parse_provider_usage, parse_stream_usage


@pytest.mark.parametrize("provider", ["gemini", "google", "vertex"])
@pytest.mark.parametrize("snake", [False, True])
def test_gemini_counts_candidates_and_thinking_without_changing_input(provider, snake):
    raw = {
        "promptTokenCount": 1000, "cachedContentTokenCount": 700,
        "candidatesTokenCount": 80, "thoughtsTokenCount": 920,
        "totalTokenCount": 2000,
    }
    if snake:
        raw = dict(zip((
            "prompt_token_count", "cached_content_token_count",
            "candidates_token_count", "thoughts_token_count", "total_token_count",
        ), raw.values()))
    usage = parse_provider_usage(provider, {"usage_metadata" if snake else "usageMetadata": raw})
    assert usage.uncached_input_tokens == 300
    assert usage.cache_read_tokens == 700
    assert usage.output_tokens == 1000
    assert usage.total_tokens == 2000


@pytest.mark.parametrize("field", ["thoughtsTokenCount", "thoughts_token_count"])
def test_thinking_only_usage_is_billable_even_without_a_visible_answer(field):
    usage = parse_provider_usage("gemini", {"usageMetadata": {field: 300}})
    assert usage.output_tokens == 300
    assert usage.total_input_tokens == 0


@pytest.mark.parametrize("field", ["thoughtsTokenCount", "thoughts_token_count"])
@pytest.mark.parametrize("bad", [-1, 1.5, "NaN", "Infinity", True, 2**63])
def test_invalid_thinking_usage_cannot_be_silently_ignored(field, bad):
    with pytest.raises(ValueError, match="finite nonnegative integer"):
        parse_provider_usage("gemini", {"usageMetadata": {
            "promptTokenCount": 1000, "candidatesTokenCount": 80, field: bad,
        }})


def test_combined_output_counter_overflow_fails_closed():
    with pytest.raises(ValueError, match="finite nonnegative integer"):
        parse_provider_usage("gemini", {"usageMetadata": {
            "candidatesTokenCount": 2**63 - 1, "thoughtsTokenCount": 1,
        }})


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("snake", [False, True])
def test_stream_merges_each_output_component_and_deduplicates_frames(reverse, snake):
    candidates = "candidates_token_count" if snake else "candidatesTokenCount"
    thoughts = "thoughts_token_count" if snake else "thoughtsTokenCount"
    key = "usage_metadata" if snake else "usageMetadata"
    frames = [{thoughts: 920}, {candidates: 80}]
    if reverse:
        frames.reverse()
    # Include stale cumulative values and repeated terminal frames.
    frames.extend([{thoughts: 900, candidates: 70}, frames[0], frames[1]])
    transcript = "".join(f"data: {json.dumps({key: frame})}\n\n" for frame in frames)
    usage = parse_stream_usage("gemini", transcript)
    assert usage is not None
    assert usage.output_tokens == 1000


def test_gemini_does_not_guess_thinking_from_total_tokens():
    usage = parse_provider_usage("gemini", {"usageMetadata": {
        "promptTokenCount": 100, "candidatesTokenCount": 10,
        "totalTokenCount": 500,
    }})
    assert usage.output_tokens == 10


def test_legacy_usage_is_not_silently_rewritten_when_thinking_is_reported():
    from entroly.usage_ledger import UsageLedger, UsagePricing

    pricing = UsagePricing.from_values(
        input_per_million=2, cache_read_per_million="0.2", output_per_million=4,
    )
    with UsageLedger() as ledger:
        options = dict(request_id="historical", provider="gemini", model="test", pricing=pricing)
        ledger.record_provider_payload(**options, payload={"usageMetadata": {
            "promptTokenCount": 1000, "cachedContentTokenCount": 700,
            "candidatesTokenCount": 80,
        }})
        with pytest.raises(ValueError, match="different provider usage"):
            ledger.record_provider_payload(**options, payload={"usageMetadata": {
                "promptTokenCount": 1000, "cachedContentTokenCount": 700,
                "candidatesTokenCount": 80, "thoughtsTokenCount": 920,
            }})
        assert ledger.get("historical").cost_micro_usd == 1060
        assert ledger.summary()["requests"] == 1


@pytest.mark.parametrize("stream", [False, True])
def test_proxy_observers_include_thinking_in_durable_cost_and_metrics(tmp_path, monkeypatch, stream):
    from entroly.proxy import PromptCompilerProxy
    from entroly.proxy_config import ProxyConfig
    from entroly.usage_ledger import UsagePricingCatalog

    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path))
    monkeypatch.setenv("ENTROLY_USAGE_LEDGER", str(tmp_path / "usage.sqlite3"))
    monkeypatch.setenv("ENTROLY_VAULT_COUPLING", "0")
    emitted = []
    monkeypatch.setattr("entroly.provider_usage_otel.emit_provider_usage",
                        lambda event, **_kwargs: emitted.append(event))
    proxy = PromptCompilerProxy(SimpleNamespace(stats=lambda: {}), ProxyConfig(provider_usage_otel=True))
    proxy._pricing_catalog = UsagePricingCatalog.from_mapping({
        "source": "fixture-only", "models": {"gemini:gemini-test": {
            "input_per_million": "2", "cache_read_per_million": "0.2",
            "output_per_million": "4",
        }},
    })
    payload = {"usageMetadata": {
        "promptTokenCount": 1000, "cachedContentTokenCount": 700,
        "candidatesTokenCount": 80, "thoughtsTokenCount": 920,
    }}

    async def run():
        for _ in range(2):
            options = dict(body={"model": "gemini-test"}, provider="gemini", request_id="replayed")
            if stream:
                await proxy._observe_stream_usage(
                    **options, transcript=f"data: {json.dumps(payload)}\n\n".encode(),
                )
            else:
                await proxy._observe_json_usage(**options, payload=payload)

    try:
        asyncio.run(run())
        summary = proxy._usage_ledger.summary()
        assert summary["requests"] == 1
        assert summary["output_tokens"] == 1000
        assert summary["cost_micro_usd"] == 4740
        assert proxy._live_output_tokens == 1000
        assert len(emitted) == 1
        assert emitted[0].usage.output_tokens == 1000
        assert emitted[0].cost_micro_usd == 4740
    finally:
        proxy._usage_ledger.close()
