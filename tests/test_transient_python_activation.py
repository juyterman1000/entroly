"""Activation history, identifiers and lock files are not retained."""
from pathlib import Path

import pytest

from entroly.agent_activation import (
    ActivationSelection, activation_status, record_lifecycle_event, run_hook,
)


def test_hook_ignores_historical_state_and_never_creates_receipts(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    old = state / "legacy.json"
    old.write_text("synthetic historical state", encoding="utf-8")
    calls = []

    def select(query, root, budget, cap):
        calls.append((query, root, budget, cap))
        return ActivationSelection("activated", ("file:synthetic.py",),
                                   "synthetic evidence", 2, True)

    def deny(*args, **kwargs):
        pytest.fail("activation attempted history I/O")

    payload = {"hook_event_name": "UserPromptSubmit", "cwd": str(project),
               "prompt": "synthetic input", "session_id": "synthetic-session",
               "transcript_path": str(state / "transcript")}
    with monkeypatch.context() as mp:
        for method in ("mkdir", "glob", "read_text", "write_text", "write_bytes"):
            mp.setattr(Path, method, deny)
        for _ in range(2):
            output = run_hook(payload, state_dir=state, selector=select)
            result = output["hookSpecificOutput"]["additionalContext"]
            assert "status: activated" in result
            assert "synthetic-session" not in result
            assert "activation_id" not in result
        for event in ("SessionStart", "SessionEnd", "PreCompact"):
            output = run_hook({**payload, "hook_event_name": event}, state_dir=state, selector=select)
            assert "no history is retained" in output["hookSpecificOutput"]["additionalContext"]
        assert activation_status(project, state_dir=state)["activation_events"] == 0
        record_lifecycle_event(project, "synthetic", "installed", state_dir=state)
    assert len(calls) == 2
    assert list(state.iterdir()) == [old]
    assert old.read_text(encoding="utf-8") == "synthetic historical state"
