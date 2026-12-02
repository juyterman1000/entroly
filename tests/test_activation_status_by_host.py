from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from entroly import agent_activation as activation


def record(project, state, host, *, native=True, recorded_at=None):
    before = set(state.rglob("events/*.json"))
    activation.run_hook(
        {"hook_event_name": "UserPromptSubmit", "prompt": "Inspect", "cwd": str(project)},
        host=host, state_dir=state,
        selector=lambda *_: activation.ActivationSelection("activated", ("app.py",), "x", 1, native),
    )
    path, = set(state.rglob("events/*.json")) - before
    if recorded_at is not None:
        item = json.loads(path.read_text())
        item["recorded_at_unix"] = recorded_at
        path.write_text(json.dumps(item))
    return path


def test_host_query_never_borrows_another_hosts_activation(tmp_path):
    state = tmp_path / "state"
    record(tmp_path, state, "claude-code")
    assert activation.activation_status(tmp_path, state_dir=state)["state"] == "active"

    report = activation.activation_status(tmp_path, state_dir=state, host="codex")
    assert report["state"] == "unobserved"
    assert report["latest"] is None
    assert report["activation_events"] == 0
    assert report["by_host"] == {}
    assert report["requested_host"] == "codex"
    assert report["host_states"]["codex"]["state"] == "unobserved"


@pytest.mark.parametrize("codex_state", ["stale", "observed_degraded", "inactive"])
def test_overview_and_host_query_agree_without_hiding_other_hosts(tmp_path, codex_state):
    state = tmp_path / "state"
    record(tmp_path, state, "codex", native=codex_state != "observed_degraded",
           recorded_at=(time.time() - activation.ACTIVE_FRESHNESS_SECONDS - 60
                        if codex_state == "stale" else None))
    if codex_state == "inactive":
        activation.record_lifecycle_event(tmp_path, "codex", "uninstalled", state_dir=state)
    record(tmp_path, state, "claude-code")

    overview = activation.activation_status(tmp_path, state_dir=state)
    selected = activation.activation_status(tmp_path, state_dir=state, host="codex")
    assert overview["state"] == "active"  # Existing project-wide contract.
    assert overview["host_states"]["claude-code"]["state"] == "active"
    assert overview["host_states"]["codex"]["state"] == codex_state
    assert selected["state"] == codex_state
    assert selected["by_host"] == {"codex": 1}
    assert selected["latest"]["host"] == "codex"


def test_history_window_is_bounded_and_visible_for_missing_host(tmp_path, monkeypatch):
    state = tmp_path / "state"
    monkeypatch.setattr(activation, "STATUS_RECEIPT_LIMIT", 2)
    for timestamp, host in enumerate(("codex", "claude-code", "claude-code"), 1):
        path = record(tmp_path, state, host)
        os.utime(path, (timestamp, timestamp))
    report = activation.activation_status(tmp_path, state_dir=state, host="codex")
    assert report["state"] == "unobserved"
    assert report["receipt_window"] == {
        "scope": "project", "limit": 2, "candidate_files": 3,
        "files_examined": 2, "truncated": True,
    }


def test_status_cli_accepts_host_and_reports_only_that_hosts_evidence(tmp_path):
    state_root = tmp_path / "entroly"
    record(tmp_path, state_root / "activation", "claude-code")
    result = subprocess.run(
        [sys.executable, "-m", "entroly.cli", "activation", "status", "--project", str(tmp_path),
         "--host", "codex", "--json"],
        env={**os.environ, "ENTROLY_DIR": str(state_root),
             "PYTHONPATH": str(Path(__file__).resolve().parents[1])},
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["state"] == "unobserved"


def test_a_later_host_failure_supersedes_its_earlier_success(tmp_path):
    state = tmp_path / "state"
    record(tmp_path, state, "codex", recorded_at=time.time() - 60)
    record(tmp_path, state, "codex", native=False)
    record(tmp_path, state, "claude-code")
    report = activation.activation_status(tmp_path, state_dir=state, host="codex")
    assert report["state"] == "observed_degraded"
    assert report["effective_activation_events"] == 1
    assert report["latest_effective"]["native_engine"] is True
    assert report["latest"]["native_engine"] is False


def test_host_queries_are_read_only_and_manual_receipts_stay_inactive(tmp_path):
    state = tmp_path / "state"
    record(tmp_path, state, "unknown")
    record(tmp_path, state, "claude-code")
    before = {path: path.read_bytes() for path in state.rglob("*") if path.is_file()}
    report = activation.activation_status(tmp_path, state_dir=state, host="unknown")
    assert report["state"] == "inactive"
    assert report["by_host"] == {"unknown": 1}
    assert before == {path: path.read_bytes() for path in state.rglob("*") if path.is_file()}
