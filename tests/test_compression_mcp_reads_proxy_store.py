"""``entroly-compression-mcp`` must resolve markers that ``entroly proxy`` wrote.

Seen with real Claude Code: the proxy stored a span in
``~/.entroly/session_rescue_recovery.json`` and printed its recovery marker;
the agent called ``retrieve_compressed_span`` with that marker and got
``not_found``, because the MCP server only looked in ``./.entroly``.
"""

from __future__ import annotations

import asyncio
import json
import re

from entroly.compression_proxy import compress_proxy_payload
from entroly.compression_retrieval_store_secure import CompressionRetrievalStore


def _call(server, name, args):
    blocks = asyncio.run(server.call_tool(name, args))
    if isinstance(blocks, tuple):
        blocks = blocks[0]
    return json.loads(blocks[0].text)


def _marker(tmp_path, rescue_path):
    original = json.dumps([{"id": i, "name": f"item{i}"} for i in range(400)])
    result = compress_proxy_payload(
        {
            "messages": [
                {"role": "user", "content": "list items"},
                {"role": "tool", "tool_call_id": "c1", "content": original},
            ]
        },
        provider="openai",
        budget_tokens=200,
        mode="elc",
        retrieval_store=CompressionRetrievalStore(rescue_path),
    )
    found = re.search(
        r"\[entroly-recovery:([0-9a-f]+):([0-9a-f]+)\]",
        result.body["messages"][1]["content"],
    )
    assert found is not None
    return original, found.group(1), found.group(2)


def test_default_mcp_server_reads_the_proxy_store(tmp_path, monkeypatch):
    from entroly.compression_mcp import create_compression_mcp_server

    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.delenv("ENTROLY_COMPRESSION_STORE", raising=False)
    monkeypatch.delenv("ENTROLY_SESSION_RESCUE_STORE", raising=False)
    monkeypatch.setenv("ENTROLY_DIR", str(home / ".entroly"))
    monkeypatch.setenv("ENTROLY_OPTIMIZATION_LEDGER", str(tmp_path / "ledger.sqlite3"))
    (home / ".entroly").mkdir()
    rescue = home / ".entroly" / "session_rescue_recovery.json"
    original, receipt, span = _marker(tmp_path, rescue)

    payload = _call(
        create_compression_mcp_server(),
        "retrieve_compressed_span",
        {"receipt_id": receipt, "span_id": span},
    )
    assert payload["status"] == "ok"
    assert payload["span"]["content"] == original


def test_other_workspace_still_cannot_read_it(tmp_path, monkeypatch):
    from entroly.compression_mcp import create_compression_mcp_server

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    monkeypatch.delenv("ENTROLY_COMPRESSION_STORE", raising=False)
    monkeypatch.delenv("ENTROLY_SESSION_RESCUE_STORE", raising=False)
    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ENTROLY_OPTIMIZATION_LEDGER", str(tmp_path / "ledger.sqlite3"))
    (tmp_path / "state").mkdir()
    monkeypatch.chdir(tmp_path / "a")
    _, receipt, span = _marker(tmp_path, tmp_path / "state" / "session_rescue_recovery.json")

    monkeypatch.chdir(tmp_path / "b")
    payload = _call(
        create_compression_mcp_server(),
        "retrieve_compressed_span",
        {"receipt_id": receipt, "span_id": span},
    )
    assert payload["status"] != "ok"
