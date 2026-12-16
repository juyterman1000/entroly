from __future__ import annotations

from entroly.compression_retrieval_store import CompressionRetrievalStore
import importlib.util

def test_retired_optimization_database_has_no_runtime_implementation(tmp_path, monkeypatch):
    import sqlite3
    import entroly

    def forbidden(*args, **kwargs):
        raise AssertionError("optimization accounting must not open SQLite")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    monkeypatch.setenv("ENTROLY_OPTIMIZATION_LEDGER", str(tmp_path / "optimization.sqlite3"))
    assert importlib.util.find_spec("entroly.optimization_ledger") is None
    assert not hasattr(entroly, "OptimizationLedger")
    assert not list(tmp_path.iterdir())



def test_retrieval_debits_store_local_compression_savings(tmp_path) -> None:
    store = CompressionRetrievalStore(
        tmp_path / "compression.json",
    )
    original = "\n".join(f"line {index} payload" for index in range(50))
    stored = store.put(
        original_text=original,
        compressed_text="summary",
        receipt={
            "original_tokens": 300,
            "compressed_tokens": 50,
            "omitted_spans": [{"start_line": 1, "end_line": 10}],
        },
    )
    span = stored.spans[0]
    inspected = store.get_span(stored.receipt_id, span.span_id)
    assert inspected is not None
    assert store.savings_summary()["retrieved_tokens"] == 0

    returned = store.retrieve_span(
        stored.receipt_id,
        span.span_id,
        retrieval_id="request-1",
    )
    assert returned is not None
    summary = store.savings_summary()
    assert summary["retrieved_tokens"] > 0
    assert summary["net_tokens_saved"] == 250 - summary["retrieved_tokens"]
    store.retrieve_span(stored.receipt_id, span.span_id, retrieval_id="request-1")
    assert store.savings_summary() == summary
    assert "retrieval_ids" not in returned.as_dict()

    reloaded = CompressionRetrievalStore(
        tmp_path / "compression.json",
    )
    assert reloaded.savings_summary() == summary


def test_old_retrieval_store_schema_loads_with_zero_retrievals_when_opted_in(
    tmp_path,
) -> None:
    path = tmp_path / "compression.json"
    path.write_text(
        '{"items":[{"receipt_id":"r","original_hash":"h",'
        '"original_tokens":20,"compressed_tokens":5,"created_ns":1,'
        '"metadata":{},"spans":[{"span_id":"s","receipt_id":"r",'
        '"start_line":1,"end_line":1,"content":"old","reason":"budget",'
        '"created_ns":1}]}]}',
        encoding="utf-8",
    )

    strict = CompressionRetrievalStore(path)
    assert strict.list_receipts() == []
    assert strict.get_span("r", "s") is None

    migrated = CompressionRetrievalStore(path, allow_legacy_unscoped=True)
    assert migrated.list_receipts()[0]["net_tokens_saved"] == 15
    span = migrated.get_span("r", "s")
    assert span is not None
    assert span.retrieval_count == 0
