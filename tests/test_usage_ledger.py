from __future__ import annotations

from decimal import Decimal

import pytest

from entroly.usage_ledger import (
    UsageLedger,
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


def test_malformed_usage_never_creates_priced_ledger_row(tmp_path) -> None:
    pricing = UsagePricing.from_values(input_per_million="2", cache_read_per_million="0.2", output_per_million="4")
    with UsageLedger(tmp_path / "usage.db") as ledger:
        with pytest.raises(ValueError, match="finite nonnegative integer"):
            ledger.record_provider_payload(request_id="poison", provider="openai", model="model",
                                           payload={"usage": {"prompt_tokens": "Infinity"}}, pricing=pricing)
        assert ledger.summary()["requests"] == 0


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


def test_ledger_is_durable_and_idempotent(tmp_path) -> None:
    path = tmp_path / "usage.sqlite3"
    pricing = UsagePricing.from_values(
        input_per_million=10,
        cache_read_per_million=1,
        output_per_million=20,
    )
    payload = {
        "usage": {
            "input_tokens": 500,
            "output_tokens": 100,
            "input_tokens_details": {"cached_tokens": 300},
        }
    }

    with UsageLedger(path) as ledger:
        event = ledger.record_provider_payload(
            request_id="request-1",
            provider="openai",
            model="model",
            payload=payload,
            pricing=pricing,
            team="platform",
            project="entroly",
        )
        assert event.usage.cache_read_tokens == 300
        assert not ledger.record(event)
        assert ledger.summary(team="platform")["requests"] == 1

    with UsageLedger(path) as reopened:
        summary = reopened.summary(project="entroly")
        assert summary["requests"] == 1
        assert summary["cache_read_tokens"] == 300
        assert summary["cache_hit_token_ratio"] == 0.6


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


def test_duplicate_request_id_rejects_conflicting_usage(tmp_path) -> None:
    import pytest

    pricing = UsagePricing.from_values(
        input_per_million=10,
        cache_read_per_million=1,
        output_per_million=20,
        source="catalog-v1",
    )
    with UsageLedger(tmp_path / "usage.sqlite3") as ledger:
        first = ledger.record_provider_payload(
            request_id="same-request",
            provider="openai",
            model="model",
            payload={"usage": {"prompt_tokens": 100, "completion_tokens": 10}},
            pricing=pricing,
        )
        repeated = ledger.record_provider_payload(
            request_id="same-request",
            provider="openai",
            model="model",
            payload={"usage": {"prompt_tokens": 100, "completion_tokens": 10}},
            pricing=pricing,
        )

        assert repeated == first
        with pytest.raises(ValueError, match="different provider usage"):
            ledger.record_provider_payload(
                request_id="same-request",
                provider="openai",
                model="model",
                payload={
                    "usage": {
                        "prompt_tokens": 999,
                        "completion_tokens": 10,
                    }
                },
                pricing=pricing,
            )

        with pytest.raises(ValueError, match="different provider usage"):
            ledger.record_provider_payload(
                request_id="same-request",
                provider="openai",
                model="model",
                payload={
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 10,
                    }
                },
                pricing=pricing,
                team="different-team",
            )


def test_unpriced_usage_preserves_tokens_and_surfaces_reconciliation_gap() -> None:
    from entroly.usage_ledger import TokenUsage

    with UsageLedger() as ledger:
        event = ledger.record_usage(
            request_id="unpriced-request",
            provider="openai",
            model="future-model",
            usage=TokenUsage(
                uncached_input_tokens=100,
                cache_read_tokens=900,
                output_tokens=50,
            ),
            pricing=None,
        )
        summary = ledger.summary()

    assert event.pricing_source == "unpriced:openai:future-model"
    assert event.cost_micro_usd == 0
    assert summary["requests"] == 1
    assert summary["cache_read_tokens"] == 900
    assert summary["unpriced_requests"] == 1
    assert summary["cache_delta_micro_usd"] is None
    assert summary["cache_delta_priced_requests"] == 0
    assert summary["cache_delta_legacy_priced_requests"] == 0


def test_net_cache_accounting_includes_write_premiums_and_reports_coverage(
    tmp_path, capsys,
) -> None:
    from dataclasses import replace
    from types import SimpleNamespace
    import json
    import sqlite3

    from entroly.cli import cmd_usage

    path = tmp_path / "usage.sqlite3"
    pricing = UsagePricing.from_values(
        input_per_million=10,
        output_per_million=20,
        cache_read_per_million=1,
        cache_write_per_million="12.50",
    )
    write = TokenUsage(cache_write_tokens=1_000)
    read = TokenUsage(cache_read_tokens=100)

    with UsageLedger(path) as ledger:
        ledger.record_usage(
            request_id="legacy", provider="anthropic", model="model",
            usage=write, pricing=pricing, occurred_at=100,
        )
    # Restore the pre-upgrade schema while retaining the original usage row.
    connection = sqlite3.connect(path)
    with connection:
        connection.execute("DROP TABLE usage_cache_deltas")
    connection.close()

    with UsageLedger(path) as ledger:
        assert ledger.summary()["cache_delta_micro_usd"] is None
        legacy, inserted = ledger.record_usage_with_status(
            request_id="legacy", provider="anthropic", model="model",
            usage=write, pricing=pricing,
        )
        assert not inserted
        assert legacy.cache_delta_micro_usd is None

        cold = ledger.record_usage(
            request_id="cold", provider="anthropic", model="model",
            usage=write, pricing=pricing, occurred_at=200,
        )
        warm = ledger.record_usage(
            request_id="warm", provider="anthropic", model="model",
            usage=read, pricing=pricing, occurred_at=300,
        )
        ledger.record_usage(
            request_id="unpriced", provider="anthropic", model="future",
            usage=read, pricing=None, occurred_at=400,
        )
        assert cold.cache_delta_micro_usd == -2_500
        assert warm.cache_delta_micro_usd == 900
        assert not ledger.record(cold)
        with pytest.raises(ValueError, match="different provider usage"):
            ledger.record(replace(cold, cache_delta_micro_usd=-2_400))

    with UsageLedger(path) as reopened:
        assert reopened.get("cold").cache_delta_micro_usd == -2_500
        summary = reopened.summary()
        assert summary["cache_delta_micro_usd"] == -1_600
        assert summary["cache_savings_micro_usd"] == 900
        assert summary["cache_delta_priced_requests"] == 2
        assert summary["cache_delta_legacy_priced_requests"] == 1
        warm_only = reopened.summary(since=250, until=350)
        assert warm_only["requests"] == 1
        assert warm_only["cache_delta_micro_usd"] == 900

    args = SimpleNamespace(
        db=str(path), model=None, provider=None, since=None, until=None, limit=10,
        csv_output=False, json_output=False,
    )
    cmd_usage(args)
    text = capsys.readouterr().out
    assert "Net cache benefit vs uncached catalog rates: -0.001600 USD" in text
    assert "(2 of 4 requests covered)" in text
    assert "Earlier priced records without signed cache accounting: 1" in text

    args.json_output = True
    cmd_usage(args)
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["cache_delta_micro_usd"] == -1_600
    deltas = {event["request_id"]: event["cache_delta_micro_usd"] for event in report["events"]}
    assert deltas == {"legacy": None, "cold": -2_500, "warm": 900, "unpriced": None}


def test_readonly_legacy_ledger_can_report_before_and_after_first_signed_write(
    tmp_path, monkeypatch,
) -> None:
    from contextlib import closing
    from pathlib import Path
    import sqlite3

    path = tmp_path / "usage.sqlite3"
    pricing = UsagePricing.from_values(
        input_per_million=10, output_per_million=20, cache_read_per_million=1,
    )
    usage = TokenUsage(cache_read_tokens=100)
    connect = sqlite3.connect

    with UsageLedger(path) as writer:
        writer.record_usage(
            request_id="legacy", provider="openai", model="model",
            usage=usage, pricing=pricing,
        )
        with closing(connect(path)) as legacy_schema:
            legacy_schema.execute("DROP TABLE usage_cache_deltas")

        with monkeypatch.context() as readonly:
            readonly.setattr(
                sqlite3, "connect",
                lambda db, **options: connect(Path(db).as_uri() + "?mode=ro", uri=True, **options),
            )
            with UsageLedger(path) as reader:
                assert reader.summary()["cache_delta_legacy_priced_requests"] == 1
                assert reader.get("legacy").cache_delta_micro_usd is None
                assert reader.query()[0].cache_delta_micro_usd is None

                writer.record_usage(
                    request_id="signed", provider="openai", model="model",
                    usage=usage, pricing=pricing,
                )
                assert reader.summary()["cache_delta_micro_usd"] == 900
                assert reader.get("signed").cache_delta_micro_usd == 900


def test_explicit_zero_cache_write_rate_is_not_replaced() -> None:
    pricing = UsagePricing.from_values(
        input_per_million=10,
        output_per_million=20,
        cache_read_per_million=1,
        cache_write_per_million=0,
    )

    assert pricing.cache_write_rate == 0


def _seed_ledger(ledger, n=5):
    """Insert n events with predictable timestamps and dimensions."""
    from entroly.usage_ledger import TokenUsage

    pricing = UsagePricing.from_values(
        input_per_million=10,
        cache_read_per_million=1,
        output_per_million=20,
    )
    base_time = 1_700_000_000.0
    for i in range(n):
        ledger.record_usage(
            request_id=f"req-{i}",
            provider="anthropic" if i % 2 == 0 else "openai",
            model="opus" if i % 2 == 0 else "gpt-4o",
            usage=TokenUsage(
                uncached_input_tokens=100 * (i + 1),
                cache_read_tokens=50 * (i + 1),
                output_tokens=20 * (i + 1),
            ),
            pricing=pricing,
            occurred_at=base_time + i * 3600,
            team="platform",
            project="test",
        )
    return base_time


def test_query_returns_events_in_reverse_chronological_order() -> None:
    with UsageLedger() as ledger:
        _seed_ledger(ledger)
        events = ledger.query(limit=10)

    assert len(events) == 5
    assert events[0].request_id == "req-4"
    assert events[-1].request_id == "req-0"
    for i in range(len(events) - 1):
        assert events[i].occurred_at >= events[i + 1].occurred_at


def test_query_filters_by_time_range() -> None:
    with UsageLedger() as ledger:
        base = _seed_ledger(ledger)
        events = ledger.query(
            since=base + 3600, until=base + 3 * 3600, limit=10
        )

    assert len(events) == 3
    request_ids = {e.request_id for e in events}
    assert request_ids == {"req-1", "req-2", "req-3"}


def test_query_filters_by_provider() -> None:
    with UsageLedger() as ledger:
        _seed_ledger(ledger)
        events = ledger.query(provider="anthropic", limit=10)

    assert all(e.provider == "anthropic" for e in events)
    assert len(events) == 3


def test_query_respects_limit_and_offset() -> None:
    with UsageLedger() as ledger:
        _seed_ledger(ledger)
        page1 = ledger.query(limit=2, offset=0)
        page2 = ledger.query(limit=2, offset=2)

    assert len(page1) == 2
    assert len(page2) == 2
    assert page1[0].request_id != page2[0].request_id


def test_count_matches_query_length() -> None:
    with UsageLedger() as ledger:
        _seed_ledger(ledger)
        total = ledger.count()
        filtered = ledger.count(provider="openai")

    assert total == 5
    assert filtered == 2


def test_export_csv_contains_header_and_all_events() -> None:
    import csv as _csv
    import io

    with UsageLedger() as ledger:
        _seed_ledger(ledger, n=3)
        output = ledger.export_csv()

    reader = _csv.reader(io.StringIO(output))
    rows = list(reader)
    assert rows[0][0] == "request_id"
    assert len(rows) == 4
    assert rows[1][2] in ("anthropic", "openai")


def test_export_csv_respects_filters() -> None:
    import csv as _csv
    import io

    with UsageLedger() as ledger:
        _seed_ledger(ledger, n=5)
        output = ledger.export_csv(provider="anthropic")

    reader = _csv.reader(io.StringIO(output))
    rows = list(reader)
    assert len(rows) == 4
    for row in rows[1:]:
        assert row[2] == "anthropic"


def test_large_csv_export_reconciles_every_request_and_cost(tmp_path, capsys) -> None:
    import csv
    import io
    import sqlite3
    from contextlib import closing
    from types import SimpleNamespace
    from entroly.cli import cmd_usage

    path = tmp_path / "usage.sqlite3"
    with UsageLedger() as ledger:
        _seed_ledger(ledger, n=10_005)
        summary = ledger.summary()
        rows = list(csv.DictReader(io.StringIO(ledger.export_csv())))
        with closing(sqlite3.connect(path)) as destination:
            ledger._conn.backup(destination)

    assert len(rows) == summary["requests"] == 10_005
    assert len({row["request_id"] for row in rows}) == 10_005
    assert rows[0]["request_id"] == "req-10004"
    assert rows[-1]["request_id"] == "req-0"
    for column in (
        "uncached_input_tokens", "cache_read_tokens", "cache_write_tokens",
        "output_tokens", "cost_micro_usd", "cache_savings_micro_usd",
    ):
        assert sum(int(row[column]) for row in rows) == summary[column]

    cmd_usage(SimpleNamespace(
        db=str(path), since=None, until=None, provider=None, model=None,
        limit=1, csv_output=True,
    ))
    assert list(csv.DictReader(io.StringIO(capsys.readouterr().out))) == rows


def test_csv_export_uses_one_snapshot_during_external_writes(tmp_path, monkeypatch) -> None:
    import csv
    import io
    from entroly.usage_ledger import UsageEvent

    path = tmp_path / "usage.sqlite3"
    with UsageLedger(path) as reader, UsageLedger(path) as writer:
        _seed_ledger(reader, n=3)
        csv_writer = csv.writer

        class ConcurrentWriter:
            def __init__(self, *args, **kwargs):
                self.writer = csv_writer(*args, **kwargs)

            def writerow(self, row):
                self.writer.writerow(row)

            def writerows(self, rows):
                # The SELECT has started, but its rows are not consumed yet.
                writer.record(UsageEvent(
                    request_id="concurrent", provider="openai", model="test",
                    usage=TokenUsage(), cost_micro_usd=0,
                    cache_savings_micro_usd=0, occurred_at=2_000_000_000,
                ))
                self.writer.writerows(rows)

        monkeypatch.setattr(csv, "writer", ConcurrentWriter)
        rows = list(csv.DictReader(io.StringIO(reader.export_csv())))
        assert len(rows) == 3
        assert "concurrent" not in {row["request_id"] for row in rows}
        assert reader.count() == 4


def test_csv_export_combines_time_and_dimension_filters() -> None:
    import csv
    import io

    with UsageLedger() as ledger:
        base = _seed_ledger(ledger)
        rows = list(csv.DictReader(io.StringIO(ledger.export_csv(
            since=base + 3600, until=base + 3 * 3600,
            provider="openai", project="test",
        ))))
        assert [row["request_id"] for row in rows] == ["req-3", "req-1"]
        # Values are parameters, not SQL; unsupported column names fail closed.
        assert len(list(csv.reader(io.StringIO(
            ledger.export_csv(project="test' OR 1=1 --"),
        )))) == 1
        with pytest.raises(ValueError, match="unsupported filters"):
            ledger.export_csv(unknown="test")


def test_csv_export_has_stable_order_for_equal_timestamps() -> None:
    import csv
    import io
    from entroly.usage_ledger import UsageEvent

    with UsageLedger() as ledger:
        for request_id in ("b", "c", "a"):
            ledger.record(UsageEvent(
                request_id=request_id, provider="openai", model="test",
                usage=TokenUsage(), cost_micro_usd=0,
                cache_savings_micro_usd=0, occurred_at=100,
            ))
        rows = list(csv.DictReader(io.StringIO(ledger.export_csv())))
    assert [row["request_id"] for row in rows] == ["c", "b", "a"]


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
