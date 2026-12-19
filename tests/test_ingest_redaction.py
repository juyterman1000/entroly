"""Every fragment is redacted on its way into the index, not only file reads.

A memory stored through MCP `remember_fragment` arrived as raw text, was kept
verbatim in the index and its on-disk checkpoint, and `recall_relevant`
returned it; the proxy would also inject it into later prompts.
"""

from __future__ import annotations

import json

from entroly.engine import EntrolyEngine

SECRET = "Zq8vT2mN5kL1xx"


def test_engine_ingest_redacts_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path / "state"))
    engine = EntrolyEngine()
    result = engine.ingest_fragment(f'DB_PASSWORD = "{SECRET}"  # from a chat\n', "notes/mem.py", 0, False)
    assert result.get("status") in {"ingested", "duplicate"}

    recalled = json.dumps(engine.recall_relevant("db password", top_k=5), default=str)
    assert "DB_PASSWORD" in recalled
    assert SECRET not in recalled
    selected = json.dumps(engine.optimize_context(2000, "db password"), default=str)
    assert SECRET not in selected


def test_redaction_leaves_ordinary_code_unchanged(tmp_path, monkeypatch):
    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path / "state"))
    engine = EntrolyEngine()
    code = "def retry(n):\n    password_hint = input()\n    return n * 2\n"
    engine.ingest_fragment(code, "file:retry.py", 0, False)
    selected = engine.optimize_context(2000, "retry")
    contents = " ".join(f.get("content", "") for f in selected.get("selected_fragments", []))
    assert "password_hint = input()" in contents
