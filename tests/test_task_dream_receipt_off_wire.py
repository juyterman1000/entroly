"""The automatic task-dream receipt must not ride along in compact MCP output.

Seen with real Claude Code calling ``optimize_context(token_budget=4000)``: the
tool result was ~9,000 tokens, 10,862 chars of them the task-dream receipt,
which the server had already written to ``receipt_path``.
"""

from __future__ import annotations

import json

from entroly.provenance import compact_optimize_result_for_wire


def _result() -> dict:
    receipt = {
        "schema": "entroly.task-dream.v1",
        "task_id": "t1",
        "related_code": ["x" * 200] * 40,
        "memory": ["y" * 200] * 10,
        "rendered_estimated_tokens": 500,
        "rendered_truncated": True,
    }
    return {
        "selected_fragments": [{"id": "a", "source": "file:a.py", "content": "pass\n"}],
        "task_dream": {
            "status": "ready",
            "prompt_overlay": "# capsule",
            "receipt": receipt,
            "receipt_path": "/tmp/receipt.json",
        },
    }


def test_compact_mode_keeps_a_pointer_not_the_receipt(monkeypatch):
    monkeypatch.delenv("ENTROLY_MCP_FULL_DIAGNOSTICS", raising=False)
    result = _result()
    compact_optimize_result_for_wire(result)
    dream = result["task_dream"]
    assert dream["prompt_overlay"] == "# capsule"
    assert dream["receipt_path"] == "/tmp/receipt.json"
    assert "related_code" not in dream["receipt"]
    assert dream["receipt"]["rendered_estimated_tokens"] == 500
    assert len(json.dumps(dream)) < 600


def test_full_diagnostics_still_returns_it(monkeypatch):
    monkeypatch.setenv("ENTROLY_MCP_FULL_DIAGNOSTICS", "1")
    result = _result()
    compact_optimize_result_for_wire(result)
    assert "related_code" in result["task_dream"]["receipt"]
