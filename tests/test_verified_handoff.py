from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from entroly.verified_handoff import chain_handoff, handoff, receive


@dataclass
class _Cert:
    claim_text: str
    label: str
    risk: float = 0.1
    proof_path: list[object] | None = None


class _Analyzer:
    def __init__(self, certificates: list[_Cert] | None = None):
        self.certificates = certificates or [
            _Cert(
                claim_text="auth uses bcrypt",
                label="grounded",
                proof_path=[SimpleNamespace(evidence="auth.py uses bcrypt")],
            )
        ]

    def analyze(self, context: str, output: str):
        del context, output
        return SimpleNamespace(certificates=self.certificates, summary_score=0.9)


def _bundle():
    return handoff(
        "auth uses bcrypt",
        "auth.py uses bcrypt",
        from_agent="agent-a",
        to_agent="agent-b",
        analyzer=_Analyzer(),
    )


def test_receive_accepts_unmodified_sealed_bundle():
    bundle = _bundle()
    assert bundle.integrity_hash
    assert receive(bundle) == "auth uses bcrypt"


def test_receive_rejects_verified_context_mutation():
    bundle = _bundle()
    sealed = bundle.integrity_hash
    bundle.verified_context = "tampered"
    assert bundle.integrity_hash == sealed
    with pytest.raises(ValueError, match="Integrity check failed"):
        receive(bundle)


def test_receive_rejects_routing_metadata_mutation():
    bundle = _bundle()
    bundle.to_agent = "attacker-controlled-target"
    with pytest.raises(ValueError, match="Integrity check failed"):
        receive(bundle)


def test_receive_rejects_unsealed_bundle_when_verification_requested():
    bundle = _bundle()
    bundle.sealed_integrity_hash = ""
    with pytest.raises(ValueError, match="no creation-time integrity seal"):
        receive(bundle)
    assert receive(bundle, verify_integrity=False) == bundle.verified_context


def test_handoff_rejects_unknown_mode_and_invalid_chain_metadata():
    with pytest.raises(ValueError, match="Unsupported WVH mode"):
        handoff("x", "x", mode="typo", analyzer=_Analyzer())
    with pytest.raises(ValueError, match="chain_position"):
        handoff("x", "x", chain_position=-1, analyzer=_Analyzer())
    with pytest.raises(ValueError, match="upstream_bundles"):
        handoff("x", "x", upstream_bundles=[""], analyzer=_Analyzer())


def test_chain_handoff_produces_independently_sealed_bundles():
    bundles = chain_handoff(
        ["agent-a", "agent-b", "agent-c"],
        "auth uses bcrypt",
        "auth.py uses bcrypt",
        analyzer=_Analyzer(),
    )
    assert len(bundles) == 2
    assert all(bundle.integrity_hash for bundle in bundles)
    assert bundles[1].upstream_bundle_ids == [bundles[0].bundle_id]
    assert receive(bundles[0])
    assert receive(bundles[1])


def test_handoff_with_real_witness_blocks_contradicted_output_claim():
    from entroly.witness import WitnessAnalyzer

    evidence = "The auth module uses bcrypt to hash passwords. Tokens are signed JWTs with a 15 minute expiry."
    output = (
        "The auth module stores passwords in plaintext using MD5. "
        "The service was written in 1997 by Acme Corporation in Berlin."
    )
    bundle = handoff(output, evidence, analyzer=WitnessAnalyzer(use_stave=False))

    claim_texts = [claim.text for claim in bundle.claims]
    assert claim_texts and all(text in output for text in claim_texts)
    assert "[BLOCKED: contradicted by evidence]" in bundle.verified_context
    assert "written in 1997" not in bundle.verified_context
    assert receive(bundle) == bundle.verified_context
