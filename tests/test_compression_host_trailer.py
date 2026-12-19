"""Tool output that a host suffixes with a ``<system-reminder>`` block.

Claude Code appends ``\\n\\n<system-reminder>...</system-reminder>`` to tool
results. Seen on real traffic through ``entroly proxy``: that trailer made a
27 KB JSON result classify as plain text, so the JSON codec never ran and the
block was forwarded whole. The body must compress on its own, the trailer must
be forwarded byte for byte, and the recovery span must be the exact body.
"""

from __future__ import annotations

import json
import re

from entroly.compression_proxy import compress_proxy_payload

TRAILER = (
    "\n\n<system-reminder>\n<total_tokens>14979503 tokens left</total_tokens>\n"
    "</system-reminder>"
)


def _json_output() -> str:
    rows = [
        {"id": i, "name": f"item{i}", "status": "ok", "tags": ["a", "b"]}
        for i in range(400)
    ]
    return json.dumps({"items": rows, "count": len(rows)}, indent=2)


def _payload(text: str) -> dict:
    return {
        "model": "claude-sonnet-4-5",
        "messages": [
            {"role": "user", "content": "list the items"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "Bash", "input": {}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": text}
                ],
            },
        ],
    }


def test_split_keeps_trailer_byte_for_byte():
    from entroly.compression_proxy import _split_host_trailer

    body = _json_output()
    head, trailer = _split_host_trailer(body + TRAILER + TRAILER)
    assert head == body
    assert trailer == TRAILER + TRAILER
    assert _split_host_trailer(body) == (body, "")
    only = TRAILER.lstrip()
    assert _split_host_trailer(only) == (only, "")


def test_json_with_host_trailer_compresses_and_recovers(tmp_path):
    from entroly.compression_retrieval_store import CompressionRetrievalStore

    body = _json_output()
    store = CompressionRetrievalStore(tmp_path / "store.json")
    result = compress_proxy_payload(
        _payload(body + TRAILER),
        provider="anthropic",
        budget_tokens=1200,
        mode="elc",
        retrieval_store=store,
    )
    content = result.body["messages"][2]["content"][0]["content"]
    assert result.changed
    assert len(content) < len(body) // 4
    assert content.endswith(TRAILER)
    marker = re.search(r"\[entroly-recovery:([0-9a-f]+):([0-9a-f]+)\]", content)
    assert marker is not None
    span = store.get_span(marker.group(1), marker.group(2))
    assert span is not None
    assert span.content == body


def _recovery_payload(text: str, tool_name: str) -> dict:
    return {
        "model": "claude-sonnet-4-5",
        "messages": [
            {"role": "user", "content": "get the full output back"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t9", "name": tool_name, "input": {}}
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t9", "content": text}
                ],
            },
        ],
    }


def test_recovery_tool_output_is_never_recompressed():
    # The agent asked for the exact original; a summary of it would send the
    # agent round the recovery loop again.
    from entroly.compression_proxy import ToolResultPolicy

    recovered = json.dumps({"status": "ok", "span": {"content": _json_output()}})
    for policy in (None, ToolResultPolicy(protect_file_reads=False)):
        result = compress_proxy_payload(
            _recovery_payload(
                recovered, "mcp__entroly-compression__retrieve_compressed_span"
            ),
            provider="anthropic",
            budget_tokens=1200,
            mode="elc",
            policy=policy,
        )
        assert result.body["messages"][2]["content"][0]["content"] == recovered
    # The same text from any other tool is still compressed.
    other = compress_proxy_payload(
        _recovery_payload(recovered, "Bash"),
        provider="anthropic",
        budget_tokens=1200,
        mode="elc",
    )
    assert other.changed
