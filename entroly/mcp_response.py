"""Storage-free MCP response projection.

Public callers get an explicitly lossy projection of known optional diagnostics.
Full callers retain all fields. Safety, provenance, failures and unknown
extensions remain inline; no recovery handle is created or implied.
"""
from __future__ import annotations

from typing import Any, Mapping

__all__ = [
    "AGENT_ESSENTIAL_KEYS",
    "DIAGNOSTIC_KEY",
    "apply_response_profile",
]

DIAGNOSTIC_KEY = "diagnostics"

# What an agent needs to act on this turn. Everything else is a receipt: real,
# worth keeping, and not worth re-reading on every call.
#
# Scalars stay even where their nested block leaves -- `tokens_saved` is the one
# number that shows the tool did something, and it costs single digits inline
# while the `savings` block it belongs to costs over a hundred.
AGENT_ESSENTIAL_KEYS = frozenset(
    {
        "selected_fragments",
        "selected",
        "selected_count",
        "tokens_used",
        "total_tokens",
        "total_fragments",
        "tokens_saved",
        "tokens_saved_this_call",
        "effective_budget",
        "user_budget",
        "budget_utilization",
        "method",
        "selector",
        "status",
        "no_match",
        "guidance",
        "error",
        "request_id",
        "response",
        DIAGNOSTIC_KEY,
    }
)



# Known optional diagnostics only. Do not use a general allowlist: a future
# safety field must not silently disappear just because it is new.
_OPTIONAL_DIAGNOSTICS = frozenset({
    "online_prism", "selection_pressure", "crystallization",
    "ravs_shadow", "task_dream", "savings",
})


def apply_response_profile(
    payload: Mapping[str, Any],
    *,
    profile: str,
    store: Any | None = None,
) -> dict[str, Any]:
    """Project a public response without storing or promising retrieval.

    The obsolete store argument is accepted for call compatibility only.
    Ask for full diagnostics on the original call if exact bytes are needed.
    A later invocation may yield different results.
    """
    original = dict(payload)
    if profile != "public" or DIAGNOSTIC_KEY in original:
        return original
    if "error" in original or original.get("status") not in (None, "ok", "success"):
        return original
    omitted = sorted(_OPTIONAL_DIAGNOSTICS.intersection(original))
    if not omitted:
        return original
    kept = {key: value for key, value in original.items() if key not in omitted}
    kept[DIAGNOSTIC_KEY] = {
        "status": "omitted",
        "keys": omitted,
        "recoverable": False,
        "full_on_initial_call": True,
    }
    return kept
