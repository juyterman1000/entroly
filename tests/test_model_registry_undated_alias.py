"""Undated provider aliases resolve to their single dated model.

Claude Code and the Anthropic SDK accept and send "claude-sonnet-4-5", the
alias of "claude-sonnet-4-5-20250929". The registry held only the dated id,
so the proxy logged "Unknown model" and planned against the 128k fallback
instead of the real 200k window, and session rescue compacted early.
"""

from __future__ import annotations

import pytest

from entroly.models.registry import resolve_model


@pytest.mark.parametrize(
    ("alias", "dated"),
    [
        ("claude-sonnet-4-5", "anthropic/claude-sonnet-4-5-20250929"),
        ("claude-haiku-4-5", "anthropic/claude-haiku-4-5-20251001"),
    ],
)
def test_undated_alias_resolves_to_the_dated_model(alias, dated):
    resolution = resolve_model(alias)
    assert resolution.capability is not None
    assert resolution.capability.id == dated
    assert resolution.context_window == 200_000
    assert resolution.warning is None
    assert resolution.exact is False


def test_a_name_that_is_not_a_dated_alias_still_falls_back():
    resolution = resolve_model("claude-sonnet-4-5-preview")
    assert resolution.capability is None
    assert "Unknown model" in (resolution.warning or "")


def test_exact_dated_ids_are_unchanged():
    resolution = resolve_model("claude-sonnet-4-5-20250929")
    assert resolution.exact is True
    assert resolution.context_window == 200_000
