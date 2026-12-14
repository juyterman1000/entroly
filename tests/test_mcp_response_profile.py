"""Public projection must be honest, compact and storage-free."""
import json

import pytest

from entroly.mcp_response import apply_response_profile


def _payload():
    return {
        "status": "ok",
        "selected_fragments": [{"text": "synthetic"}],
        "tokens_saved": 123,
        "context_assurance": {"verdict": "uncertain"},
        "provenance": {"turn": 1},
        "injection_scan": {"matches": ["synthetic warning"]},
        "future_safety_field": True,
        "online_prism": {"synthetic": "x " * 1000},
        "savings": {"synthetic": "y " * 1000},
    }


@pytest.mark.parametrize("profile", ["full", "", "unknown", "FULL"])
def test_nonpublic_preserves_all_fields(profile):
    payload = _payload()
    assert apply_response_profile(payload, profile=profile) == payload


def test_public_reduces_only_known_optional_fields_and_never_stores():
    class Refuses:
        def store(self, **kwargs):
            pytest.fail("must not store")
    payload = _payload()
    result = apply_response_profile(payload, profile="public", store=Refuses())
    assert result["diagnostics"] == {
        "status": "omitted",
        "keys": ["online_prism", "savings"],
        "recoverable": False,
        "full_on_initial_call": True,
    }
    for key in set(payload) - {"online_prism", "savings"}:
        assert result[key] == payload[key]
    assert len(json.dumps(result)) < len(json.dumps(payload)) * .75
    assert "online_prism" in payload  # no input mutation


@pytest.mark.parametrize("addition", [
    {"error": "synthetic"}, {"status": "failed"}, {"status": "degraded"},
    {"diagnostics": {"status": "existing"}},
])
def test_failure_and_existing_diagnostics_remain_inline(addition):
    payload = {**_payload(), **addition}
    assert apply_response_profile(payload, profile="public") == payload


def test_no_optional_fields_no_metadata_overhead():
    assert apply_response_profile({"status": "ok"}, profile="public") == {"status": "ok"}
