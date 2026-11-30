"""An omission reason must describe why *that* chunk was left out.

The reason was a default string overwritten only for the budget, redundancy and
adjacency cases. When selection failed closed on relevance and selected
nothing, no override fired, so a 16-token chunk under a 20-token budget was
reported as "lower ranked than selected context under token budget" -- below a
selected context that did not exist, and inside a budget that did not bind.

No test asserted any reason string before this file, which is why the default
survived. `omission_reason` is inside `reproducibility_hash`, so both the
Python selector and the Rust selector carry the same branch.
"""

from __future__ import annotations

import tempfile

from entroly.sdk import create_context_receipt

TWO_FILES = {
    "checkout.py": (
        "def checkout(subtotal, rate):\n"
        "    return apply_tax(subtotal, rate)\n"
    ),
    "tax.py": (
        "def apply_tax(subtotal, rate):\n"
        "    # round once after adding tax\n"
        "    return round(subtotal * (1 + rate), 2)\n"
    ),
}


def _receipt(query: str, budget: int) -> dict:
    with tempfile.TemporaryDirectory() as store:
        return create_context_receipt(
            TWO_FILES,
            query=query,
            budget=budget,
            chunk_tokens=100,
            overlap_tokens=0,
            recoverable=True,
            store_dir=store,
        )


def test_an_empty_selection_does_not_blame_a_selected_context_that_is_absent():
    receipt = _receipt("where is the invoice total rounded?", 20)
    if receipt["selected_context"]:
        # Selection matched; this case is covered by the sibling test below.
        return

    reasons = {c["source_path"]: c["omission_reason"] for c in receipt["omitted_context"]}
    assert reasons, "an empty selection must still enumerate what was omitted"

    for path, reason in reasons.items():
        assert "lower ranked than selected context" not in reason, (
            f"{path} blames a selected context, but nothing was selected: {reason!r}"
        )

    # At least one omitted chunk fits the budget, so "budget_limit" cannot be
    # the whole story either.
    fits = [
        c for c in receipt["omitted_context"]
        if c["token_count"] <= receipt["token_budget"]
    ]
    if fits:
        assert any(
            "no_relevant_match" in c["omission_reason"] for c in fits
        ), f"a chunk inside the budget was not attributed to relevance: {reasons}"


def test_the_empty_selection_is_disclosed_at_the_top_level_too():
    receipt = _receipt("where is the invoice total rounded?", 20)
    if receipt["selected_context"]:
        return
    joined = " ".join(receipt.get("warnings", []))
    assert "failed closed" in joined, (
        f"an empty selection must say so in warnings, got {receipt.get('warnings')!r}"
    )


def test_a_matching_query_still_reports_budget_limit_for_the_loser():
    """The populated-selection path keeps its original reasons."""
    receipt = _receipt("Where does checkout round the invoice total?", 20)
    assert receipt["selected_context"], "this query is expected to match"
    reasons = [c["omission_reason"] for c in receipt["omitted_context"]]
    assert reasons, "something must be omitted at a 20-token budget"
    assert any("budget_limit" in r for r in reasons), reasons
    assert not any("no_relevant_match" in r for r in reasons), (
        f"relevance was not the reason here: {reasons}"
    )
