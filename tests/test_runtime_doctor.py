from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import entroly.cli as cli
import entroly.runtime_doctor as doctor_module
from entroly.runtime_doctor import SCHEMA_VERSION, runtime_doctor


def _capabilities(native: bool = False) -> dict:
    return {
        "schema_version": "entroly.runtime-capabilities.v1",
        "engine": {"native": {"available": native}},
    }


def _status(healthy: bool = False) -> dict:
    return {
        "schema_version": "entroly.runtime-status.v1",
        "healthy": healthy,
    }


def test_runtime_doctor_reports_warnings_without_claiming_failure(tmp_path: Path) -> None:
    report = runtime_doctor(
        data_dir=tmp_path / "state",
        capability_factory=lambda: _capabilities(False),
        status_factory=lambda *, port: _status(False),
    )

    assert report["schema_version"] == SCHEMA_VERSION
    assert report["healthy"] is True
    assert report["summary"]["errors"] == 0
    assert report["summary"]["warnings"] == 2
    assert report["claims"]["provider_connectivity_verified"] is False
    assert report["claims"]["production_readiness_implied"] is False
    rendered = json.dumps(report)
    assert str(tmp_path) not in rendered


def test_runtime_doctor_fails_closed_on_invalid_configuration(tmp_path: Path) -> None:
    data_dir = tmp_path / "state"
    data_dir.mkdir()
    (data_dir / "config.json").write_text("{not-json", encoding="utf-8")

    report = runtime_doctor(
        data_dir=data_dir,
        capability_factory=lambda: _capabilities(True),
        status_factory=lambda *, port: _status(True),
    )

    assert report["healthy"] is False
    assert report["summary"]["errors"] == 1
    assert {
        "name": "runtime_config",
        "status": "error",
        "detail": "invalid_json",
    } in report["checks"]


def test_doctor_separates_work_graph_from_context_engine_health(tmp_path):
    report = runtime_doctor(
        data_dir=tmp_path,
        capability_factory=lambda: {
            "engine": {"native": {"installed": True, "healthy": True}},
            "multi_agent": {"work_graph": {"available": False, "reason": "missing_symbols"}},
        },
        status_factory=lambda **_: _status(True),
    )
    checks = {check["name"]: check for check in report["checks"]}
    assert checks["native_engine"]["status"] == "pass"
    assert checks["work_graph"]["status"] == "warning"
    assert checks["work_graph"]["detail"] == "missing_symbols"


def test_cmd_doctor_json_uses_machine_readable_exit_contract(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(cli, "_ENTROLY_DIR", tmp_path)
    monkeypatch.setattr(
        doctor_module,
        "runtime_doctor",
        lambda **_kwargs: {
            "schema_version": SCHEMA_VERSION,
            "healthy": False,
            "summary": {"passed": 1, "warnings": 0, "errors": 1},
            "checks": [],
            "capabilities_schema": "entroly.runtime-capabilities.v1",
            "status_schema": "entroly.runtime-status.v1",
            "claims": {
                "provider_connectivity_verified": False,
                "production_readiness_implied": False,
            },
        },
    )

    result = cli.cmd_doctor(
        SimpleNamespace(port=9377, privacy=False, json_output=True)
    )

    assert result == 1
    assert json.loads(capsys.readouterr().out)["healthy"] is False


@pytest.mark.parametrize(
    "argv,handler_name",
    [
        (["doctor", "--json"], "cmd_doctor"),
        (["capabilities", "--json"], "cmd_capabilities"),
        (["usage", "--json"], "cmd_usage"),
        (["usage", "--csv"], "cmd_usage"),
        (["ravs", "report", "--format", "json"], "cmd_ravs"),
        (["telemetry", "status", "--json"], "cmd_telemetry"),
        (["attach", "list", "--json"], "cmd_attach"),
    ],
)
def test_structured_cli_dispatch_skips_intro_and_update_checks(
    argv, handler_name, tmp_path, monkeypatch, capsys
) -> None:
    """Fresh automation must not create welcome state or poll for updates."""
    import sys

    from entroly import product_telemetry

    marker = tmp_path / ".welcome_shown"
    monkeypatch.setattr(cli, "_ENTROLY_DIR", tmp_path)
    monkeypatch.setattr(cli, "_FIRST_RUN_MARKER", marker)
    monkeypatch.setenv("ENTROLY_ENABLE_UPDATE_CHECK", "1")
    monkeypatch.setattr(sys, "argv", ["entroly", *argv])
    monkeypatch.setattr(product_telemetry, "capture_cli_result", lambda *a, **k: None)
    monkeypatch.setattr(product_telemetry, "flush", lambda: None)

    def unexpected_update():
        pytest.fail("structured output invoked the startup update check")

    def handler(_args):
        print('{"healthy":false}')
        return 1

    def exit_cli(code):
        raise SystemExit(code)

    monkeypatch.setattr(cli, "_check_for_update", unexpected_update)
    monkeypatch.setattr(cli, handler_name, handler)
    monkeypatch.setattr(cli.os, "_exit", exit_cli)

    with pytest.raises(SystemExit) as stopped:
        cli.main()

    assert stopped.value.code == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"healthy": False}
    assert captured.err == ""
    assert not marker.exists()
