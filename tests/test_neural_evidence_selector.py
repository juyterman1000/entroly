from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pytest

from entroly.compression_retrieval_store import CompressionRetrievalStore, RecoveryStorageRemovedError
from entroly.neural_evidence_selector import (
    EvidenceSpan,
    LocalTransformerEncoder,
    NeuralSelectionPolicy,
    persist_neural_selection,
    describe_omitted_spans,
    recover_from_caller_source,
    select_neural_evidence,
)


@dataclass
class FakeEncoder:
    vectors: dict[str, Sequence[float]]
    model_id: str = "fixture-transformer"
    fingerprint: str = "a" * 64

    def encode(self, texts: Sequence[str]) -> list[Sequence[float]]:
        return [self.vectors[text] for text in texts]


class BrokenEncoder:
    model_id = "broken"
    fingerprint = "b" * 64

    def encode(self, texts: Sequence[str]) -> list[Sequence[float]]:
        raise RuntimeError("model unavailable")


def _span(
    span_id: str,
    text: str,
    *,
    tokens: int = 3,
    ordinal: int = 0,
    mandatory: bool = False,
    evidence_value: float = 0.0,
    future_utility: float = 0.0,
) -> EvidenceSpan:
    return EvidenceSpan(
        span_id=span_id,
        source=f"{span_id}.txt",
        text=text,
        token_count=tokens,
        ordinal=ordinal,
        end_char=len(text),
        mandatory=mandatory,
        evidence_value=evidence_value,
        future_utility=future_utility,
    )


def test_local_transformer_rejects_remote_model_identifier(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="local directory"):
        LocalTransformerEncoder("sentence-transformers/all-MiniLM-L6-v2")

    empty = tmp_path / "empty-model"
    empty.mkdir()
    encoder = LocalTransformerEncoder(empty)
    with pytest.raises(ValueError, match="no files"):
        _ = encoder.fingerprint


def test_lexical_neural_agreement_uses_neural_selector() -> None:
    query = "auth refresh timeout"
    spans = [
        _span("answer", "auth refresh timeout at retry boundary"),
        _span("noise", "billing invoice completed", ordinal=1),
    ]
    encoder = FakeEncoder(
        {
            query: [1.0, 0.0],
            spans[0].text: [1.0, 0.0],
            spans[1].text: [0.0, 1.0],
        }
    )

    result = select_neural_evidence(query, spans, budget_tokens=3, encoder=encoder)

    assert [span.span_id for span in result.selected] == ["answer"]
    assert result.receipt["mode"] == "neural"
    assert result.receipt["reason"] == "lexical_neural_agreement"
    assert result.receipt["model"]["fingerprint_sha256"] == "a" * 64


def test_uncertain_disagreement_abstains_to_lexical_baseline() -> None:
    query = "auth timeout"
    spans = [
        _span("lexical", "auth timeout exact terms"),
        _span("semantic", "credential renewal stalled", ordinal=1),
    ]
    encoder = FakeEncoder(
        {
            query: [1.0, 0.0],
            spans[0].text: [0.79, 0.61],
            spans[1].text: [0.80, 0.60],
        }
    )

    result = select_neural_evidence(query, spans, budget_tokens=3, encoder=encoder)

    assert [span.span_id for span in result.selected] == ["lexical"]
    assert result.receipt["mode"] == "lexical_fallback"
    assert result.receipt["reason"] == "uncertain_neural_disagreement"
    assert result.receipt["abstained"] is True


def test_calibrated_margin_can_override_lexical_champion() -> None:
    query = "auth timeout"
    spans = [
        _span("lexical", "auth timeout exact terms"),
        _span("semantic", "credential renewal stalled", ordinal=1),
    ]
    encoder = FakeEncoder(
        {
            query: [1.0, 0.0],
            spans[0].text: [0.4, 0.9165],
            spans[1].text: [1.0, 0.0],
        }
    )
    policy = NeuralSelectionPolicy(
        calibrated_override_margin=0.10,
        calibration_id="squad-v2-calibration-fixture",
    )

    result = select_neural_evidence(
        query, spans, budget_tokens=3, encoder=encoder, policy=policy
    )

    assert [span.span_id for span in result.selected] == ["semantic"]
    assert result.receipt["reason"] == "calibrated_neural_override"
    assert result.receipt["policy"]["calibration_id"] == "squad-v2-calibration-fixture"


def test_uncalibrated_disagreement_keeps_both_channels_when_budget_allows() -> None:
    query = "auth timeout"
    spans = [
        _span("lexical", "auth timeout exact terms"),
        _span("semantic", "credential renewal stalled", ordinal=1),
        _span("noise", "invoice completed", ordinal=2),
    ]
    encoder = FakeEncoder(
        {
            query: [1.0, 0.0],
            spans[0].text: [0.4, 0.9165],
            spans[1].text: [1.0, 0.0],
            spans[2].text: [0.0, 1.0],
        }
    )

    result = select_neural_evidence(query, spans, budget_tokens=6, encoder=encoder)

    assert [span.span_id for span in result.selected] == ["lexical", "semantic"]
    assert result.receipt["reason"] == "disagreement_dual_channel_guard"


def test_mandatory_evidence_over_budget_is_visible_and_never_dropped() -> None:
    query = "incident"
    spans = [
        _span("locked", "incident INC-77", tokens=5, mandatory=True),
        _span("noise", "normal request", tokens=2, ordinal=1),
    ]

    result = select_neural_evidence(query, spans, budget_tokens=3, encoder=None)

    assert [span.span_id for span in result.selected] == ["locked"]
    assert result.receipt["reason"] == "mandatory_evidence_exceeds_budget"
    assert result.receipt["budget_exceeded"] is True


def test_missing_declared_evidence_abstains_to_full_passthrough() -> None:
    spans = [
        _span("one", "first source"),
        _span("two", "second source", ordinal=1),
    ]

    result = select_neural_evidence(
        "find INC-404",
        spans,
        budget_tokens=3,
        encoder=None,
        required_evidence=["INC-404"],
    )

    assert [span.span_id for span in result.selected] == ["one", "two"]
    assert result.receipt["reason"] == "required_evidence_not_found"
    assert result.receipt["missing_required_evidence"] == ["INC-404"]
    assert result.receipt["budget_exceeded"] is True


def test_encoder_failure_is_explicit_and_falls_back() -> None:
    query = "auth timeout"
    spans = [
        _span("answer", "auth timeout exact terms"),
        _span("noise", "billing complete", ordinal=1),
    ]

    result = select_neural_evidence(
        query, spans, budget_tokens=3, encoder=BrokenEncoder()
    )

    assert [span.span_id for span in result.selected] == ["answer"]
    assert result.receipt["reason"] == "neural_encoder_failed:RuntimeError"


def test_doptimal_term_prefers_a_nonredundant_semantic_direction() -> None:
    query = "topic alpha"
    spans = [
        _span("champion", "topic alpha primary", tokens=2),
        _span("duplicate", "topic alpha duplicate", tokens=2, ordinal=1),
        _span("complement", "topic alpha complementary", tokens=2, ordinal=2),
    ]
    encoder = FakeEncoder(
        {
            query: [1.0, 0.0],
            spans[0].text: [1.0, 0.0],
            spans[1].text: [0.995, 0.1],
            spans[2].text: [0.72, 0.694],
        }
    )
    policy = NeuralSelectionPolicy(
        diversity_weight=20.0, relevance_floor=0.0, diversity_power=1.0
    )

    result = select_neural_evidence(
        query, spans, budget_tokens=4, encoder=encoder, policy=policy
    )

    assert [span.span_id for span in result.selected] == ["champion", "complement"]


def test_future_utility_is_separate_from_current_query_relevance() -> None:
    query = "current incident"
    spans = [
        _span("current", "current incident evidence", tokens=2),
        _span("duplicate", "current incident repeated", tokens=2, ordinal=1),
        _span(
            "future",
            "durable decision needed by the next task",
            tokens=2,
            ordinal=2,
            future_utility=1.0,
        ),
    ]
    encoder = FakeEncoder(
        {
            query: [1.0, 0.0],
            spans[0].text: [1.0, 0.0],
            spans[1].text: [0.9, 0.4359],
            spans[2].text: [0.1, 0.995],
        }
    )
    policy = NeuralSelectionPolicy(
        diversity_weight=0.0,
        future_utility_weight=1.0,
    )

    result = select_neural_evidence(
        query, spans, budget_tokens=4, encoder=encoder, policy=policy
    )

    assert [span.span_id for span in result.selected] == ["current", "future"]
    future_record = next(
        record for record in result.receipt["spans"] if record["span_id"] == "future"
    )
    assert future_record["future_utility"] == 1.0
    assert future_record["selection_utility"] == pytest.approx(1.1, abs=1e-5)


def _host_recovery_fixture():
    original = "auth timeout answer\nbilling history omitted\nfuture decision"
    texts = original.splitlines()
    spans = []
    offset = 0
    for i, text in enumerate(texts):
        spans.append(EvidenceSpan(
            span_id=str(i), source="incident.txt", text=text, token_count=3,
            ordinal=i, start_char=offset, end_char=offset + len(text),
        ))
        offset += len(text) + 1
    query = "auth timeout"
    encoder = FakeEncoder({
        query: [1.0, 0.0], texts[0]: [1.0, 0.0],
        texts[1]: [0.0, 1.0], texts[2]: [0.0, -1.0],
    })
    result = select_neural_evidence(query, spans, budget_tokens=3, encoder=encoder)
    assert [span.span_id for span in result.selected] == ["0"]
    return original, spans, result


def test_omitted_spans_rehydrate_from_caller_owned_original_without_io(monkeypatch):
    original, spans, result = _host_recovery_fixture()
    def deny(*args, **kwargs):
        pytest.fail("unexpected recovery storage I/O")
    with monkeypatch.context() as mp:
        for name in ("open", "read_text", "write_text", "mkdir"):
            mp.setattr(Path, name, deny)
        descriptors = describe_omitted_spans(
            original_text=original, spans=spans, result=result)
        assert [d["span_id"] for d in descriptors] == ["1", "2"]
        assert [recover_from_caller_source(original, d, source="incident.txt")
                for d in descriptors] == ["billing history omitted", "future decision"]


def test_caller_source_offsets_must_match():
    from dataclasses import replace
    original, spans, result = _host_recovery_fixture()
    spans[1] = replace(spans[1], start_char=spans[1].start_char - 1)
    with pytest.raises(ValueError, match="offsets do not match"):
        describe_omitted_spans(original_text=original, spans=spans, result=result)


def test_caller_descriptors_reject_partial_receipt():
    original, spans, result = _host_recovery_fixture()
    result.receipt["spans"].pop()
    with pytest.raises(ValueError, match="every source span"):
        describe_omitted_spans(original_text=original, spans=spans, result=result)


def test_retired_persistence_does_not_attempt_disk_write_or_read(tmp_path, monkeypatch):
    original, spans, result = _host_recovery_fixture()
    path = tmp_path / "legacy.json"
    path.write_text("synthetic old history", encoding="utf-8")
    def deny(*args, **kwargs):
        pytest.fail("retired recovery touched disk")
    with monkeypatch.context() as mp:
        for name in ("open", "read_text", "write_text", "mkdir", "stat"):
            mp.setattr(Path, name, deny)
        store = CompressionRetrievalStore(path)
        with pytest.raises(RecoveryStorageRemovedError):
            persist_neural_selection(store, original_text=original, spans=spans, result=result)
        assert store.list_receipts() == []
        assert store.retrieve_span("old", "old") is None
    assert path.read_text(encoding="utf-8") == "synthetic old history"


def test_caller_recovery_detects_changed_content_wrong_source_and_receipt_binding():
    original, spans, result = _host_recovery_fixture()
    descriptors = describe_omitted_spans(original_text=original, spans=spans, result=result)
    changed = original.replace("billing", "changed")
    with pytest.raises(ValueError, match="content hash mismatch"):
        recover_from_caller_source(changed, descriptors[0], source="incident.txt")
    with pytest.raises(ValueError, match="source mismatch"):
        recover_from_caller_source(original, descriptors[0], source="other.txt")
    result.receipt["spans"][1]["content_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="binding mismatch"):
        describe_omitted_spans(original_text=original, spans=spans, result=result)
