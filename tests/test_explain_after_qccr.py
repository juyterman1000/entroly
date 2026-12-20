"""``explain_selection`` must describe a QCCR selection, not deny it happened.

Seen through Claude Code: ``optimize_context`` returned twelve fragments
selected by QCCR, then ``explain_context`` answered "No optimization has been
run yet" because QCCR never runs the native optimizer.
"""

from __future__ import annotations

import pytest

from entroly.engine import EntrolyEngine


def test_explain_reports_the_qccr_selection(tmp_path, monkeypatch):
    monkeypatch.setenv("ENTROLY_DIR", str(tmp_path / "state"))
    engine = EntrolyEngine()
    if not engine._use_rust:
        pytest.skip("QCCR selects through the Rust core; the fallback never takes this path")
    for index in range(6):
        engine.ingest_fragment(
            f"def follow_redirects_{index}(request):\n"
            f"    return send_with_redirects(request, limit={index})\n",
            source=f"pkg/mod{index}.py",
        )
    result = engine.optimize_context(4000, "where are redirects followed")
    assert result.get("selector") == "qccr"
    explained = engine.explain_selection()
    assert "error" not in explained
    assert explained["selector"] == "qccr"
    assert len(explained["included"]) == len(result["selected_fragments"])
    assert all(item["reason"] for item in explained["included"])
    sources = {item["source"] for item in explained["included"]}
    assert sources == {f.get("source") for f in result["selected_fragments"]}
