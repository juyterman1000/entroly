from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import pytest

from entroly.agent_activation import (
    ACTIVE_FRESHNESS_SECONDS,
    ActivationSelection,
    activation_status,
    configure_cursor_hook,
    configure_kiro_hook,
    hook_context,
    parse_hook_input,
    run_hook,
)
import entroly.agent_activation as activation_module


def test_host_hook_activates_without_any_model_mcp_call(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    state = tmp_path / "state"
    observed: dict[str, object] = {}
    prompt = "Fix the retry race without weakening evidence checks"

    def selector(query: str, cwd: Path, budget: int, max_files: int):
        observed.update(
            query=query,
            cwd=cwd,
            budget=budget,
            max_files=max_files,
        )
        return ActivationSelection(
            status="activated",
            sources=("entroly/retry.py",),
            context="def retry(): ...",
            selected_tokens=17,
            native_engine=True,
        )

    output = run_hook(
        {
            "hook_event_name": "UserPromptSubmit",
            "prompt": prompt,
            "cwd": str(project),
            "session_id": "private-session-id",
        },
        host="claude-code",
        token_budget=900,
        max_files=80,
        state_dir=state,
        selector=selector,
    )

    assert observed == {
        "query": prompt,
        "cwd": project.resolve(),
        "budget": 900,
        "max_files": 80,
    }
    hook_output = output["hookSpecificOutput"]
    assert hook_output["hookEventName"] == "UserPromptSubmit"
    assert "performed by the host hook" in hook_output["additionalContext"]
    assert "entroly/retry.py" in hook_output["additionalContext"]

    report = activation_status(project, state_dir=state)
    assert report["state"] == "active"
    assert report["activation_events"] == 1
    assert report["by_host"] == {"claude-code": 1}
    receipt = report["latest"]
    assert receipt["prompt_persisted"] is False
    assert receipt["prompt_sha256"]
    persisted = Path(receipt["receipt_path"]) if "receipt_path" in receipt else next(
        (state / report["project_fingerprint"] / "events").glob("*.json")
    )
    raw = persisted.read_text(encoding="utf-8")
    assert prompt not in raw
    assert "private-session-id" not in raw


def test_hook_delivery_preserves_complete_fragments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(activation_module, "MAX_CONTEXT_CHARS", 48)
    monkeypatch.setattr(activation_module, "DEFAULT_MAX_SOURCES", 2)
    (tmp_path / "oversized.py").write_text("x" * 100, encoding="utf-8")
    fragments = [
        {"source": "file:oversized.py#2", "content": "x" * 100, "token_count": 100},
        {"source": "empty.py", "content": "", "token_count": 99},
        {"source": "a.py", "content": "first", "token_count": 4},
        {"source": "b.py", "content": "second", "token_count": 5},
        {"source": "c.py", "content": "third", "token_count": 6},
    ]
    sources, context, tokens, detail = activation_module._format_selected_fragments(fragments, tmp_path)
    assert sources == ("a.py", "b.py")
    assert context == "SOURCE: a.py\nfirst\n\nSOURCE: b.py\nsecond"
    assert len(context) <= 48
    assert tokens == 9
    assert "delivery omitted 3 of 5 selected fragments" in detail
    assert "Inspect project file `oversized.py`" in detail


def test_hook_delivery_counts_formatted_headers_and_separators(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(activation_module, "MAX_CONTEXT_CHARS", len("SOURCE: a.py\nx\n\nSOURCE: b.py\ny") - 1)
    fragments = [
        {"source": "a.py", "content": "x", "token_count": 1},
        {"source": "b.py", "content": "y", "token_count": 1},
    ]
    sources, context, tokens, detail = activation_module._format_selected_fragments(fragments, tmp_path)
    assert sources == ("a.py",)
    assert context == "SOURCE: a.py\nx"
    assert tokens == 1
    assert "delivery omitted 1 of 2 selected fragments" in detail
    assert "Search the project" in detail


def test_omitted_source_hint_stays_inside_project(tmp_path: Path) -> None:
    (tmp_path / "outside.py").write_text("secret", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()
    fragments = [{"source": "file:../outside.py", "content": ""}]
    sources, context, tokens, detail = activation_module._format_selected_fragments(fragments, project)
    assert (sources, context, tokens) == ((), "", 0)
    assert "delivery omitted 1 of 1 selected fragments" in detail
    assert "Search the project" in detail
    assert "outside.py" not in detail


def test_activated_hook_exposes_delivery_omissions(tmp_path: Path) -> None:
    detail = "delivery omitted 1 of 2 selected fragments"
    selection = ActivationSelection("activated", ("a.py",), "source", 1, True, detail)
    out = run_hook(
        {"hook_event_name": "UserPromptSubmit", "prompt": "review", "cwd": str(tmp_path)},
        host="claude-code", state_dir=tmp_path / "state", selector=lambda *_: selection,
    )
    assert detail in out["hookSpecificOutput"]["additionalContext"]
    assert activation_status(tmp_path, state_dir=tmp_path / "state")["latest"]["detail"] == detail

def test_gemini_before_agent_injects_turn_context(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    output = run_hook(
        {"hook_event_name": "BeforeAgent", "prompt": "Review auth", "cwd": str(project)},
        state_dir=tmp_path / "state",
        selector=lambda *_: ActivationSelection(
            "no_match", (), "", 0, True, "no relevant local evidence"
        ),
    )
    assert output["hookSpecificOutput"]["hookEventName"] == "BeforeAgent"
    assert "status: no_match" in output["hookSpecificOutput"]["additionalContext"]


def test_codex_environment_is_recorded_without_noisy_success_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    output = run_hook(
        {"hook_event_name": "UserPromptSubmit", "prompt": "Review auth", "cwd": ""},
        state_dir=tmp_path / "state",
        selector=lambda *_: ActivationSelection("no_match", (), "", 0, True),
    )
    assert "systemMessage" not in output
    assert activation_status(project_dir=Path.cwd(), state_dir=tmp_path / "state")[
        "by_host"
    ] == {"codex": 1}


def test_cursor_environment_supplies_project_and_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("CURSOR_PROJECT_DIR", str(project))
    observed: dict[str, object] = {}

    def selector(query: str, cwd: Path, _budget: int, _max_files: int):
        observed.update(query=query, cwd=cwd)
        return ActivationSelection("no_match", (), "", 0, True)

    run_hook(
        {"hook_event_name": "UserPromptSubmit", "prompt": "Review auth"},
        state_dir=tmp_path / "state",
        selector=selector,
    )
    assert observed == {"query": "Review auth", "cwd": project.resolve()}
    report = activation_status(project, state_dir=tmp_path / "state")
    assert report["state"] == "active"
    assert report["by_host"] == {"cursor": 1}


def test_kiro_prompt_submit_uses_environment_and_emits_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("USER_PROMPT", "Find the budget accounting bug")
    observed: dict[str, object] = {}

    def selector(query: str, cwd: Path, budget: int, max_files: int):
        observed.update(query=query, cwd=cwd)
        return ActivationSelection(
            "activated", ("entroly/budget.py",), "budget evidence", 12, True
        )

    output = run_hook(
        {
            "hook_event_name": "promptSubmit",
            "cwd": str(project),
            "session_id": "kiro-session",
        },
        host="kiro",
        state_dir=tmp_path / "state",
        selector=selector,
    )

    assert observed == {
        "query": "Find the budget accounting bug",
        "cwd": project.resolve(),
    }
    context = hook_context(output)
    assert "performed by the host hook" in context
    assert "entroly/budget.py" in context
    assert activation_status(project, state_dir=tmp_path / "state")["by_host"] == {
        "kiro": 1
    }


def test_kiro_hook_install_is_idempotent_and_uninstall_is_recoverable(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()

    installed = configure_kiro_hook(project)
    assert installed["status"] == "installed"
    target = Path(installed["path"])
    assert target.is_file()
    assert configure_kiro_hook(project)["status"] == "already_installed"

    disabled = configure_kiro_hook(project, uninstall=True)
    assert disabled["status"] == "disabled"
    assert not target.exists()
    assert Path(disabled["recoverable_at"]).is_file()


def test_kiro_hook_install_refuses_unrecognized_content(tmp_path: Path) -> None:
    project = tmp_path / "project"
    target = project / ".kiro" / "hooks" / "entroly-activation.json"
    target.parent.mkdir(parents=True)
    target.write_text('{"version":"v1","hooks":[]}', encoding="utf-8")

    report = configure_kiro_hook(project)
    assert report["status"] == "conflict"
    assert json.loads(target.read_text(encoding="utf-8"))["hooks"] == []


def test_kiro_force_install_preserves_unrecognized_content(tmp_path: Path) -> None:
    project = tmp_path / "project"
    target = project / ".kiro" / "hooks" / "entroly-activation.json"
    target.parent.mkdir(parents=True)
    original = '{"version":"v1","hooks":[{"name":"customer-hook"}]}'
    target.write_text(original, encoding="utf-8")

    report = configure_kiro_hook(project, force=True)

    assert report["status"] == "installed"
    assert Path(report["backup"]).read_text(encoding="utf-8") == original
    assert json.loads(target.read_text(encoding="utf-8"))["hooks"][0]["name"].startswith(
        "Entroly"
    )


def test_cursor_hook_merge_preserves_settings_and_is_reversible(tmp_path: Path) -> None:
    project = tmp_path / "project"
    target = project / ".claude" / "settings.local.json"
    target.parent.mkdir(parents=True)
    target.write_text(
        json.dumps({"permissions": {"allow": ["Read"]}, "hooks": {"Stop": []}}),
        encoding="utf-8",
    )
    original = target.read_bytes()

    installed = configure_cursor_hook(project)
    assert installed["status"] == "installed"
    assert Path(installed["backup"]).is_file()
    document = json.loads(target.read_text(encoding="utf-8"))
    assert document["permissions"] == {"allow": ["Read"]}
    assert document["hooks"]["Stop"] == []
    assert len(document["hooks"]["UserPromptSubmit"]) == 1
    assert configure_cursor_hook(project)["status"] == "already_installed"

    disabled = configure_cursor_hook(project, uninstall=True)
    assert disabled["status"] == "disabled"
    after = json.loads(target.read_text(encoding="utf-8"))
    assert after["permissions"] == {"allow": ["Read"]}
    # Uninstall gives back the original file: no empty UserPromptSubmit list
    # (which this test used to pin) and no reformatting left behind.
    assert "UserPromptSubmit" not in after["hooks"]
    assert target.read_bytes() == original
    assert Path(disabled["recoverable_at"]).is_file()


def test_cursor_hook_refuses_invalid_existing_settings(tmp_path: Path) -> None:
    project = tmp_path / "project"
    target = project / ".claude" / "settings.local.json"
    target.parent.mkdir(parents=True)
    target.write_text("not-json", encoding="utf-8")

    report = configure_cursor_hook(project)
    assert report["status"] == "conflict"
    assert target.read_text(encoding="utf-8") == "not-json"


def test_atomic_config_replace_restores_original_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    target = project / ".claude" / "settings.local.json"
    target.parent.mkdir(parents=True)
    original = '{"permissions":{"allow":["Read"]}}'
    target.write_text(original, encoding="utf-8")
    real_replace = os.replace

    def fail_new_config(source, destination):
        if Path(source).name.startswith(".entroly-config-"):
            raise OSError("simulated replacement failure")
        return real_replace(source, destination)

    monkeypatch.setattr(activation_module.os, "replace", fail_new_config)
    with pytest.raises(OSError, match="simulated replacement failure"):
        configure_cursor_hook(project)

    assert target.read_text(encoding="utf-8") == original


def test_activation_failure_fails_open_without_leaking_exception(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()

    def broken(*_):
        raise RuntimeError("secret provider token")

    output = run_hook(
        {"prompt": "continue my task", "cwd": str(project)},
        state_dir=tmp_path / "state",
        selector=broken,
    )
    context = output["hookSpecificOutput"]["additionalContext"]
    assert "status: error" in context
    assert "secret provider token" not in context
    assert activation_status(project, state_dir=tmp_path / "state")["state"] == (
        "observed_degraded"
    )


def test_latest_failed_hook_does_not_leave_status_active(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    state = tmp_path / "state"
    payload = {"prompt": "inspect", "cwd": str(project)}
    run_hook(
        payload,
        state_dir=state,
        selector=lambda *_: ActivationSelection("activated", ("app.py",), "x", 1, True),
    )

    def broken(*_):
        raise RuntimeError("failed")

    run_hook(payload, state_dir=state, selector=broken)
    report = activation_status(project, state_dir=state)
    assert report["state"] == "observed_degraded"
    assert report["activation_events"] == 2
    assert report["effective_activation_events"] == 1
    assert report["latest"]["status"] == "error"
    assert report["latest_effective"]["status"] == "activated"


def test_install_is_not_reported_as_activation(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    report = activation_status(project, state_dir=tmp_path / "state")
    assert report["state"] == "unobserved"
    assert report["activation_events"] == 0


def test_old_effective_receipt_is_reported_as_stale(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    state = tmp_path / "state"
    run_hook(
        {"prompt": "inspect", "cwd": str(project)},
        state_dir=state,
        selector=lambda *_: ActivationSelection("activated", ("app.py",), "x", 1, True),
    )
    receipt_path = next(state.rglob("*.json"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["recorded_at_unix"] = time.time() - ACTIVE_FRESHNESS_SECONDS - 60
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")

    report = activation_status(project, state_dir=state)
    assert report["state"] == "stale"
    assert report["latest_age_seconds"] > ACTIVE_FRESHNESS_SECONDS


def test_hook_clamps_resource_controls(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    observed: dict[str, int] = {}

    def selector(_query: str, _cwd: Path, budget: int, max_files: int):
        observed.update(budget=budget, max_files=max_files)
        return ActivationSelection("no_match", (), "", 0, True)

    run_hook(
        {"prompt": "inspect", "cwd": str(project)},
        token_budget=10**9,
        max_files=10**9,
        state_dir=tmp_path / "state",
        selector=selector,
    )
    assert observed == {"budget": 8_000, "max_files": 1_000}


def test_hook_input_requires_bounded_json_object() -> None:
    assert parse_hook_input('{"prompt":"hello"}') == {"prompt": "hello"}
    with pytest.raises(ValueError, match="JSON object"):
        parse_hook_input("[]")
    with pytest.raises(ValueError, match="1 MiB"):
        parse_hook_input(json.dumps({"prompt": "x" * 1_048_576}))


def _degraded_selection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Drive `_select_with_engine` down its no-native-engine branch.

    The branch returns before `auto_index`, so a stub engine carrying
    ``_use_rust = False`` is the whole fixture; nothing has to be indexed.
    """
    import entroly.engine as engine_module

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setattr(
        activation_module, "_default_state_dir", lambda: tmp_path / "state" / "inner"
    )

    class _PythonOnlyEngine:
        _use_rust = False

        def __init__(self, *_args, **_kwargs) -> None:
            pass

    monkeypatch.setattr(engine_module, "EntrolyEngine", _PythonOnlyEngine)
    return activation_module._select_with_engine("why is selection empty", project, 800, 10)


def test_degraded_detail_names_the_derived_native_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stale core must say it is stale, not merely that something is wrong.

    This line prints ahead of every prompt, and when it carried no cause the
    three states it collapses -- absent, stale, incomplete -- were
    indistinguishable to the reader, who then has to go and ask
    `native_status` by hand. Each has a different fix, so the cost of omitting
    the cause is a wrong repair attempt, which is the same reasoning behind
    `fallback_reason` existing at all.
    """
    import entroly.native_status as native_status_module

    stale = native_status_module.NativeStatus(
        available=True,
        module=object(),  # type: ignore[arg-type]
        version="1.0.86",
        path="/stub/entroly_core.pyd",
        missing_symbols=(),
        version_ok=False,
    )
    monkeypatch.setattr(native_status_module, "native_status", lambda *_: stale)

    selection = _degraded_selection(tmp_path, monkeypatch)

    assert selection.status == "degraded"
    assert selection.native_engine is False
    # The specific, actionable content: which version is loaded and what is
    # required. Asserting on the rendered reason rather than a fixed sentence
    # keeps this test honest if `fallback_reason` rewords.
    assert "1.0.86" in selection.detail
    assert native_status_module.MIN_ENTROLY_CORE_VERSION in selection.detail
    assert native_status_module.fallback_reason(stale) in selection.detail
    # The cause-agnostic word stays: it is what makes the sentence true for
    # every cause, and tests/test_native_cause_claims_are_derived.py whitelists
    # it precisely because it asserts nothing the module has not checked.
    assert "unavailable" in selection.detail
    assert "no context was injected" in selection.detail


def test_degraded_detail_claims_no_cause_it_did_not_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A present-but-unusable core must not be reported as missing.

    The failure this guards is specific: reaching for "not installed" in this
    branch is the natural phrasing and is false for every cause except one.
    Here the core is importable and complete, so the only honest reading is
    that it is present and still unusable.
    """
    import entroly.native_status as native_status_module

    healthy = native_status_module.NativeStatus(
        available=True,
        module=object(),  # type: ignore[arg-type]
        version="1.0.87",
        path="/stub/entroly_core.pyd",
        missing_symbols=(),
        version_ok=True,
    )
    monkeypatch.setattr(native_status_module, "native_status", lambda *_: healthy)

    detail = _degraded_selection(tmp_path, monkeypatch).detail

    assert "present but not usable" in detail
    assert "not installed" not in detail
    assert "below the required" not in detail


@pytest.mark.skipif(os.name == "nt", reason="Windows retains legacy path normalization")
def test_activation_fingerprints_distinguish_case_sensitive_projects(tmp_path: Path) -> None:
    first = tmp_path / "Project"
    second = tmp_path / "project"
    first.mkdir()
    if second.exists():
        pytest.skip("filesystem is case insensitive")
    second.mkdir()
    state = tmp_path / "state"

    def selection(*_args):
        return ActivationSelection("activated", ("a.py",), "pass", 1, True)

    run_hook(
        {"hook_event_name": "UserPromptSubmit", "prompt": "review", "cwd": str(first)},
        host="claude-code", state_dir=state, selector=selection,
    )
    legacy_path = str(first.resolve()).replace("\\", "/").casefold()
    legacy_key = hashlib.sha256(legacy_path.encode("utf-8")).hexdigest()[:16]
    legacy_events = state / legacy_key / "events"
    legacy_events.mkdir(parents=True, exist_ok=True)
    (legacy_events / "legacy.json").write_text(
        json.dumps({"source_root": str(first.resolve())}),
        encoding="utf-8",
    )

    first_report = activation_status(first, state_dir=state)
    second_report = activation_status(second, state_dir=state)
    assert first_report["project_fingerprint"] != legacy_key
    assert second_report["project_fingerprint"] != legacy_key
    assert first_report["project_fingerprint"] != second_report["project_fingerprint"]
    assert first_report["state"] == "active"
    assert first_report["activation_events"] == 1
    assert second_report["activation_events"] == 0


@pytest.mark.skipif(os.name == "nt", reason="backslash is a Windows path separator")
def test_activation_fingerprints_preserve_literal_posix_backslash(tmp_path: Path) -> None:
    literal = tmp_path / "a\\b"
    nested = tmp_path / "a" / "b"
    literal.mkdir()
    nested.mkdir(parents=True)
    assert activation_module._project_fingerprint(literal) != activation_module._project_fingerprint(nested)


def test_volatile_state_omits_what_it_cannot_derive(tmp_path: Path) -> None:
    """A directory with no git history must yield no git facts, not wrong ones.

    The whole value of this block is that a reader may trust it over their own
    recollection. One invented field destroys that, so absence is the only
    acceptable answer when a fact is not derivable.
    """
    plain = tmp_path / "not-a-repo"
    plain.mkdir()

    facts = activation_module._volatile_state(plain)

    for git_only in ("head", "branch", "vs_upstream", "worktree"):
        assert git_only not in facts, f"{git_only} was invented outside a repository"
    # Package facts do not depend on git and must still be present.
    assert facts.get("package_version"), "package version should still resolve"


@pytest.mark.parametrize("event", ["PreCompact", "SessionStart", "SessionEnd"])
def test_lifecycle_notices_are_transient(tmp_path: Path, event: str) -> None:
    project = tmp_path / "project"
    project.mkdir()
    state = tmp_path / "state"
    payload = {"hook_event_name": event, "cwd": str(project),
               "session_id": "synthetic-private-session", "trigger": "synthetic-private-trigger"}
    for _ in range(3):
        output = run_hook(payload, state_dir=state)
        context = output["hookSpecificOutput"]["additionalContext"]
        assert output["hookSpecificOutput"]["hookEventName"] == event
        assert context
        assert "synthetic-private" not in context
        assert not state.exists()
        assert not list(project.iterdir())
        if event == "PreCompact":
            assert "compaction boundary" in context and "lossy" in context
        elif event == "SessionStart":
            assert "no previous-session history" in context
        else:
            assert "no departure record" in context


def test_lifecycle_does_not_consult_old_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    project.mkdir()
    state = tmp_path / "state"
    state.mkdir()
    legacy = state / "session-departure.json"
    legacy.write_text("synthetic-private-old-session", encoding="utf-8")
    def unexpected(*args, **kwargs):
        pytest.fail("lifecycle event must not read history or inspect the worktree")
    monkeypatch.setattr(activation_module, "_git_value", unexpected)
    with monkeypatch.context() as mp:
        mp.setattr(Path, "read_text", unexpected)
        mp.setattr(os, "open", unexpected)
        for event in ("SessionStart", "SessionEnd", "PreCompact"):
            output = run_hook({"hook_event_name": event, "cwd": str(project)}, state_dir=state)
            assert "synthetic-private" not in output["hookSpecificOutput"]["additionalContext"]
    assert legacy.read_text(encoding="utf-8") == "synthetic-private-old-session"
    assert list(state.iterdir()) == [legacy]


def _init_repo_with(tmp_path: Path, names: list[str]) -> Path:
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    run = lambda *a: subprocess.run(  # noqa: E731 - terse by design in a fixture
        a, cwd=str(repo), capture_output=True, text=True, check=False
    )
    run("git", "init", "-q", ".")
    run("git", "config", "user.email", "t@t")
    run("git", "config", "user.name", "t")
    for name in names:
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("seed\n", encoding="utf-8")
    run("git", "add", "-A")
    run("git", "commit", "-q", "-m", "init")
    for name in names:
        (repo / name).write_text("modified\n", encoding="utf-8")
    return repo


SECRET_SHAPED = ["config/.env.production", "id_rsa", "aws_secret_access_key.pem"]


def test_secret_shaped_filenames_are_not_disclosed_by_lifecycle(tmp_path: Path) -> None:
    repo = _init_repo_with(tmp_path, [*SECRET_SHAPED, "normal.py"])
    state = tmp_path / "state"
    for event in ("SessionEnd", "SessionStart", "PreCompact"):
        output = run_hook({"hook_event_name": event, "cwd": str(repo)}, state_dir=state)
        context = output["hookSpecificOutput"]["additionalContext"]
        for name in [*SECRET_SHAPED, "normal.py"]:
            assert name not in context
        assert not state.exists()


def test_path_classification_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the policy cannot be consulted, a path must not be assumed safe."""
    import builtins

    real_import = builtins.__import__

    def deny(name, *args, **kwargs):
        if "work_graph_path_policy" in name:
            raise ImportError("policy unavailable")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", deny)

    assert activation_module._safe_path("config/.env.production") == "[unclassified]"
    assert activation_module._safe_path("normal.py") == "[unclassified]"


def test_clean_worktree_reports_clean_not_unknown(tmp_path: Path) -> None:
    """A clean checkout is "nothing changed", never "git could not answer".

    `git status --porcelain` prints nothing when the worktree is clean, and
    `_git_value` collapsed empty output to None, so `_modified_tracked_paths`
    returned the failure sentinel and the `worktree` fact vanished from the
    anchor. A developer with uncommitted work never sees this; CI checks out
    clean and hit it immediately.

    The two states must stay distinguishable: [] means nothing changed, None
    means the question could not be answered.
    """
    import subprocess

    repo = tmp_path / "clean"
    repo.mkdir()
    run = lambda *a: subprocess.run(  # noqa: E731 - terse by design in a fixture
        a, cwd=str(repo), capture_output=True, text=True, check=False
    )
    run("git", "init", "-q", ".")
    run("git", "config", "user.email", "t@t")
    run("git", "config", "user.name", "t")
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    run("git", "add", "-A")
    run("git", "commit", "-q", "-m", "init")
    if not (repo / ".git").exists():  # pragma: no cover - git unavailable
        pytest.skip("git unavailable")

    paths = activation_module._modified_tracked_paths(repo)
    assert paths == [], f"a clean worktree must be [], got {paths!r}"

    facts = activation_module._volatile_state(repo)
    assert facts.get("worktree") == "clean", (
        "the anchor must say 'clean', not omit the fact"
    )


def test_porcelain_parsing_does_not_truncate_the_first_path() -> None:
    """The first modified path must survive verbatim.

    `git status --porcelain` uses a two-character status field whose first
    character is often a space (' M path'). Stripping the whole command output
    removes that leading space on the *first line only*, shifting one path left
    by a character -- ' M pay.py' was reported as 'ay.py'. Every other line was
    unaffected, so the result stayed a plausible-looking filename and the count
    stayed correct, which is why it survived both the unit tests and a reading
    of the output.
    """
    repo_root = Path(__file__).resolve().parent.parent
    if not (repo_root / ".git").exists():  # pragma: no cover - env dependent
        pytest.skip("not run from a git checkout")

    paths = activation_module._modified_tracked_paths(repo_root)
    if paths is None:  # pragma: no cover - restricted git in some CI sandboxes
        pytest.skip("git could not answer here; nothing to check for truncation")
    for path in paths:
        assert not path.startswith(("ay.py", "/")), f"suspicious path: {path!r}"
        # A truncated path loses its leading character, so any entry that does
        # not exist on disk while its one-character-extended sibling does is the
        # signature of this bug.
        if not (repo_root / path).exists():
            for prefix in "abcdefghijklmnopqrstuvwxyz._":
                assert not (repo_root / (prefix + path)).exists(), (
                    f"{path!r} looks truncated: {prefix + path!r} exists"
                )


def test_modified_paths_distinguishes_clean_from_unknown(tmp_path: Path) -> None:
    """[] and None are different facts and must not collapse."""
    plain = tmp_path / "not-a-repo"
    plain.mkdir()
    assert activation_module._modified_tracked_paths(plain) is None


def test_new_session_has_no_implicit_history(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    state = tmp_path / "state"
    run_hook({"hook_event_name": "SessionEnd", "cwd": str(project),
              "session_id": "synthetic-prior"}, host="codex", state_dir=state)
    output = run_hook({"hook_event_name": "SessionStart", "cwd": str(project)},
                      host="claude-code-or-compatible", state_dir=state)
    context = output["hookSpecificOutput"]["additionalContext"]
    assert "no previous-session history" in context
    assert "codex" not in context
    assert "synthetic-prior" not in context
    assert not state.exists()


def test_volatile_state_reports_head_and_branch_inside_a_repository() -> None:
    """The positive case, which absence-only tests cannot cover.

    This exists because of a real miss: batching the two `rev-parse` calls into
    `rev-parse --short HEAD --abbrev-ref HEAD` returns
    `fatal: Needed a single revision` (exit 128), so `head` and `branch` --
    the two facts that most often catch a stale claim -- silently vanished while
    every other field still rendered. The suite passed, because it only asserted
    that git facts are *absent* outside a repository.
    """
    repo_root = Path(__file__).resolve().parent.parent
    if not (repo_root / ".git").exists():  # pragma: no cover - env dependent
        pytest.skip("not run from a git checkout")

    facts = activation_module._volatile_state(repo_root)

    assert facts.get("head"), "head missing inside a git repository"
    assert facts.get("branch"), "branch missing inside a git repository"
    assert re.fullmatch(r"[0-9a-f]{7,40}", facts["head"]), (
        f"head is not an object id: {facts['head']!r}"
    )
    assert "fatal" not in facts["head"] and "fatal" not in facts["branch"]


def test_anchor_omits_healthy_facts_but_surfaces_unhealthy_ones() -> None:
    """The anchor is a per-turn tax, so it must not spend tokens on good news.

    Measured at 113 tokens, 9.4% of the 1,200-token default this hook runs at.
    `package_path` and `native_engine` are only interesting when wrong, so
    confirming them every turn is pure cost. Dropping them while healthy is
    safe precisely because the unhealthy forms still carry their own markers.
    """
    healthy = {
        "head": "abc1234",
        "branch": "main",
        "package_version": "1.0.93",
        "package_path": r"C:\repo",
        "native_engine": "usable (1.0.93)",
    }
    rendered = activation_module._render_volatile_state(healthy)
    assert "head" in rendered and "branch" in rendered
    assert "package_path" not in rendered, "healthy path should not be restated"
    assert "native_engine" not in rendered, "a usable engine is not news"

    unhealthy = dict(healthy)
    unhealthy["package_path"] = r"C:\other  <-- NOT the source_root above"
    unhealthy["native_engine"] = "entroly_core 1.0.91 is below the required 1.0.93"
    rendered = activation_module._render_volatile_state(unhealthy)
    assert "NOT the source_root" in rendered, "a wrong-tree import must still show"
    assert "below the required" in rendered, "a degraded engine must still show"


def test_volatile_state_survives_a_broken_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The submit path must not fail because git did."""

    def exploding(*_args, **_kwargs):
        raise OSError("git is not installed")

    monkeypatch.setattr(activation_module.subprocess, "run", exploding)
    plain = tmp_path / "proj"
    plain.mkdir()

    facts = activation_module._volatile_state(plain)

    assert "head" not in facts
    assert isinstance(facts, dict)


def test_volatile_state_flags_a_package_loaded_from_another_tree(
    tmp_path: Path,
) -> None:
    """The wrong-tree import must be visible, not merely reported as a version.

    A second checkout reports a plausible older version, which reads as "this
    tree is behind" rather than "you imported the wrong tree". Provenance is
    what separates the two, so the path travels with the version and a mismatch
    is called out rather than left for the reader to notice.
    """
    elsewhere = tmp_path / "some-other-checkout"
    elsewhere.mkdir()

    facts = activation_module._volatile_state(elsewhere)

    assert "NOT the source_root" in facts.get("package_path", ""), (
        "a package loaded from outside the project root must be flagged"
    )


def test_degraded_turn_still_delivers_verified_ground_truth(tmp_path: Path) -> None:
    """The turn that injects no evidence is the one that most needs facts.

    Before this, a non-activated status returned only the header and a detail
    line, so the turn on which a model is most likely to answer from recall was
    the turn that received nothing to check against.
    """
    project = tmp_path / "project"
    project.mkdir()

    output = run_hook(
        {"prompt": "what did we land earlier?", "cwd": str(project)},
        state_dir=tmp_path / "state",
        selector=lambda *_: ActivationSelection(
            "degraded", (), "", 0, False, "native engine unavailable (stub)"
        ),
    )
    context = output["hookSpecificOutput"]["additionalContext"]

    assert "status: degraded" in context
    assert "verified_now" in context, "a degraded turn delivered no ground truth"
    assert "Prefer these over" in context
    assert "package_version" in context
