from __future__ import annotations

from decimal import Decimal

import pytest

from entroly.usage_ledger import (
    TokenUsage,
    UsagePricing,
    UsagePricingCatalog,
    parse_provider_usage,
    parse_stream_usage,
    price_usage,
)


@pytest.mark.parametrize("field", [
    "input_per_million", "output_per_million", "cache_read_per_million", "cache_write_per_million",
])
@pytest.mark.parametrize("invalid", ["NaN", "sNaN", "Infinity", "-Infinity", "not-a-rate"])
def test_nonfinite_or_invalid_usage_pricing_fails_closed(field: str, invalid: str) -> None:
    rates = dict(input_per_million="2", output_per_million="4", cache_read_per_million="0.2")
    rates[field] = invalid
    with pytest.raises(ValueError, match="finite nonnegative"):
        UsagePricing.from_values(**rates)
    with pytest.raises(ValueError, match="finite nonnegative"):
        UsagePricingCatalog.from_mapping({"models": {"openai:my-model": rates}})


@pytest.mark.parametrize("invalid", ["NaN", "sNaN", "Infinity", "-Infinity"])
def test_direct_usage_pricing_rejects_nonfinite_decimal(invalid: str) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        UsagePricing(Decimal(invalid), Decimal("1"), Decimal("0.1"))


@pytest.mark.parametrize("provider,payload", [
    ("openai", {"usage": {"prompt_tokens": float("inf"), "completion_tokens": 1}}),
    ("anthropic", {"usage": {"input_tokens": float("inf"), "output_tokens": 1}}),
    ("gemini", {"usageMetadata": {"promptTokenCount": float("inf"), "candidatesTokenCount": 1}}),
])
def test_invalid_provider_infinite_token_counter_cannot_crash_parsing(provider, payload) -> None:
    with pytest.raises(ValueError, match="finite nonnegative integer"):
        parse_provider_usage(provider, payload)


@pytest.mark.parametrize("invalid", ["NaN", "sNaN", "Infinity", "-Infinity", "not-numeric", "-10", "1.5", True, 2**63])
def test_invalid_present_provider_counter_never_produces_zero_billing(invalid) -> None:
    payload = {"usage": {"prompt_tokens": invalid, "completion_tokens": 1}}
    with pytest.raises(ValueError, match="finite nonnegative integer"):
        parse_provider_usage("openai", payload)


@pytest.mark.parametrize("provider,payload", [
    ("openai", {"usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 200}}}),
    ("gemini", {"usageMetadata": {"promptTokenCount": 100, "cachedContentTokenCount": 200}}),
])
def test_cache_read_more_than_input_is_unpriced_not_clamped(provider, payload) -> None:
    with pytest.raises(ValueError, match="cache-read tokens cannot exceed"):
        parse_provider_usage(provider, payload)


@pytest.mark.parametrize("provider,field", [
    ("openai", "usage"), ("anthropic", "usage"), ("gemini", "usageMetadata"),
])
def test_empty_usage_metadata_is_not_valid_zero_cost_evidence(provider, field) -> None:
    with pytest.raises(ValueError, match="no recognized token counters"):
        parse_provider_usage(provider, {field: {}})


def test_missing_counters_in_partial_stream_frame_remain_zero() -> None:
    usage = parse_provider_usage("anthropic", {"usage": {"output_tokens": 5}})
    assert usage.total_input_tokens == 0
    assert usage.output_tokens == 5


def test_usage_normalization_has_no_sqlite_side_effect(tmp_path, monkeypatch):
    import sqlite3
    from entroly import usage_ledger

    def forbidden(*args, **kwargs):
        pytest.fail("usage normalization and pricing must not open a database")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    monkeypatch.setenv("ENTROLY_USAGE_LEDGER", str(tmp_path / "usage.db"))
    assert not hasattr(usage_ledger, "UsageLedger")
    assert not hasattr(usage_ledger, "sqlite3")
    pricing = UsagePricing.from_values(input_per_million=2, cache_read_per_million=".2", output_per_million=4)
    with pytest.raises(ValueError, match="finite nonnegative integer"):
        parse_provider_usage("openai", {"usage": {"prompt_tokens": "Infinity"}})
    usage = parse_provider_usage("openai", {"usage": {"prompt_tokens": 100, "completion_tokens": 10}})
    assert price_usage(usage, pricing) == (240, 0)
    assert not list(tmp_path.iterdir())



def test_direct_usage_pricing_still_accepts_numeric_literals() -> None:
    price = UsagePricing(2, 4, 0.5)
    assert price.input_per_million == 2
    assert price.output_per_million == 4
    assert price.cache_read_per_million == Decimal("0.5")
    assert price_usage(TokenUsage(uncached_input_tokens=100, cache_read_tokens=100), price) == (250, 150)


def test_openai_usage_separates_cached_from_uncached_tokens() -> None:
    usage = parse_provider_usage(
        "openai",
        {
            "usage": {
                "prompt_tokens": 1_000,
                "completion_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 600},
            }
        },
    )
    pricing = UsagePricing.from_values(
        input_per_million=10,
        cache_read_per_million=1,
        output_per_million=20,
        source="test-catalog",
    )

    assert usage.uncached_input_tokens == 400
    assert usage.cache_read_tokens == 600
    assert price_usage(usage, pricing) == (6_600, 5_400)


def test_anthropic_usage_keeps_cache_write_category() -> None:
    usage = parse_provider_usage(
        "anthropic",
        {
            "usage": {
                "input_tokens": 50,
                "cache_read_input_tokens": 900,
                "cache_creation_input_tokens": 100,
                "output_tokens": 25,
            }
        },
    )

    assert usage.total_input_tokens == 1_050
    assert usage.cache_write_tokens == 100


def test_gemini_usage_accepts_camel_case_usage_metadata() -> None:
    usage = parse_provider_usage(
        "gemini",
        {
            "usageMetadata": {
                "promptTokenCount": 1_000,
                "cachedContentTokenCount": 700,
                "candidatesTokenCount": 80,
            }
        },
    )

    assert usage.uncached_input_tokens == 300
    assert usage.cache_read_tokens == 700
    assert usage.output_tokens == 80


def test_stream_usage_reads_openai_terminal_frame() -> None:
    transcript = (
        'data: {"id":"x","choices":[{"delta":{"content":"hi"}}]}\n\n'
        'data: {"id":"x","choices":[],"usage":{"prompt_tokens":1000,'
        '"completion_tokens":50,"prompt_tokens_details":{"cached_tokens":800}}}\n\n'
        "data: [DONE]\n\n"
    )

    usage = parse_stream_usage("openai", transcript)

    assert usage is not None
    assert usage.uncached_input_tokens == 200
    assert usage.cache_read_tokens == 800
    assert usage.output_tokens == 50


def test_stream_usage_merges_anthropic_start_and_delta() -> None:
    transcript = (
        'data: {"type":"message_start","message":{"usage":{'
        '"input_tokens":100,"cache_read_input_tokens":900,'
        '"cache_creation_input_tokens":0,"output_tokens":1}}}\n\n'
        'data: {"type":"message_delta","usage":{"output_tokens":75}}\n\n'
    )

    usage = parse_stream_usage("anthropic", transcript)

    assert usage is not None
    assert usage.uncached_input_tokens == 100
    assert usage.cache_read_tokens == 900
    assert usage.output_tokens == 75


def test_pricing_catalog_resolves_exact_then_provider_default() -> None:
    catalog = UsagePricingCatalog.from_mapping(
        {
            "source": "contract-2026-q2",
            "models": {
                "openai:gpt-test": {
                    "input_per_million": "10",
                    "output_per_million": "20",
                    "cache_read_per_million": "1",
                },
                "anthropic:*": {
                    "input_per_million": "8",
                    "output_per_million": "16",
                    "cache_read_per_million": "0.8",
                    "cache_write_per_million": "10",
                },
            },
        }
    )

    exact = catalog.resolve("openai", "gpt-test")
    fallback = catalog.resolve("anthropic", "claude-future")

    assert exact is not None
    assert exact.input_per_million == 10
    assert exact.source == "contract-2026-q2:openai:gpt-test"
    assert fallback is not None
    assert fallback.cache_write_rate == 10
    assert catalog.resolve("gemini", "missing") is None


def test_per_call_cache_delta_keeps_write_premiums():
    from entroly.usage_ledger import _price_usage_with_cache_delta

    pricing = UsagePricing.from_values(
        input_per_million=10, output_per_million=20,
        cache_read_per_million=1, cache_write_per_million="12.50",
    )
    assert _price_usage_with_cache_delta(TokenUsage(cache_write_tokens=1000), pricing) == (12500, -2500)
    assert _price_usage_with_cache_delta(TokenUsage(cache_read_tokens=100), pricing) == (100, 900)



def test_explicit_zero_cache_write_rate_is_not_replaced() -> None:
    pricing = UsagePricing.from_values(
        input_per_million=10,
        output_per_million=20,
        cache_read_per_million=1,
        cache_write_per_million=0,
    )

    assert pricing.cache_write_rate == 0

def test_stream_ignores_empty_usage_placeholders_but_not_invalid_counters() -> None:
    from entroly.usage_ledger import parse_stream_usage
    transcript = (
        'data: {"type":"message_start","message":{"usage":{}}}\n\n'
        'data: {"type":"message_delta","usage":{"output_tokens":8}}\n\n'
    )
    usage = parse_stream_usage("anthropic", transcript)
    assert usage is not None
    assert usage.output_tokens == 8
    assert usage.total_input_tokens == 0
    assert parse_stream_usage("anthropic", 'data: {"usage":{}}\n\n') is None
    with pytest.raises(ValueError, match="finite nonnegative integer"):
        parse_stream_usage("anthropic", 'data: {"usage":{"output_tokens":"Infinity"}}\n\n')


@pytest.mark.parametrize("field", ["uncached_input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens", "cache_write_1h_tokens"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), 1.25, "not-numeric", True])
def test_direct_token_usage_rejects_poisoned_counters(field, bad) -> None:
    values = {"uncached_input_tokens": 1, "cache_read_tokens": 1,
              "cache_write_tokens": 3, "output_tokens": 1}
    values[field] = bad
    with pytest.raises(ValueError, match="finite nonnegative integer"):
        TokenUsage(**values)


def test_direct_token_usage_coerces_exact_numeric_inputs() -> None:
    usage = TokenUsage(uncached_input_tokens="5", cache_read_tokens=Decimal("2"),
                       cache_write_tokens=3.0, output_tokens=7,
                       cache_write_1h_tokens="1")
    assert (usage.uncached_input_tokens, usage.cache_read_tokens,
            usage.cache_write_tokens, usage.output_tokens,
            usage.cache_write_1h_tokens) == (5, 2, 3, 7, 1)
    assert all(isinstance(getattr(usage, key), int)
               for key in ("uncached_input_tokens", "cache_read_tokens",
                           "cache_write_tokens", "output_tokens", "cache_write_1h_tokens"))
