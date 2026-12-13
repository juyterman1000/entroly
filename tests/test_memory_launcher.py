from __future__ import annotations

import sys

import pytest

from entroly import __version__, _docker_launcher


class _FakeStdin:
    def __init__(self, tty: bool) -> None:
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def test_bare_launcher_shows_help_in_terminal(monkeypatch) -> None:
    calls: list[str] = []

    monkeypatch.setattr("entroly.cli.main", lambda: calls.append("cli"))
    monkeypatch.setattr(_docker_launcher, "_run_native", lambda: calls.append("native"))
    monkeypatch.setattr(sys, "argv", ["entroly"])
    monkeypatch.setattr(sys, "stdin", _FakeStdin(tty=True))

    _docker_launcher.launch()

    assert calls == ["cli"]


def test_bare_launcher_starts_mcp_under_stdio(monkeypatch) -> None:
    calls: list[str] = []

    monkeypatch.setattr("entroly.cli.main", lambda: calls.append("cli"))
    monkeypatch.setattr(_docker_launcher, "_run_native", lambda: calls.append("native"))
    monkeypatch.setattr(sys, "argv", ["entroly"])
    monkeypatch.setattr(sys, "stdin", _FakeStdin(tty=False))

    _docker_launcher.launch()

    assert calls == ["native"]


def test_docker_launcher_does_not_dispatch_removed_memory_cli(monkeypatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr("entroly.cli.main", lambda: calls.append("cli"))
    monkeypatch.setattr(_docker_launcher, "_docker_available",
                        lambda: pytest.fail("removed command must not inspect Docker"))
    monkeypatch.setattr(_docker_launcher, "_run_native",
                        lambda: pytest.fail("removed command must not start MCP"))
    monkeypatch.setattr(sys, "argv", ["entroly", "memory", "stats"])
    _docker_launcher.launch()
    assert calls == ["cli"]

@pytest.mark.parametrize(
    "command",
    ["go", "optimize", "verify-claims", "witness", "daemon", "unknown-command"],
)
def test_docker_launcher_routes_every_non_serve_command_locally(
    monkeypatch, command: str
) -> None:
    calls: list[str] = []

    monkeypatch.setattr("entroly.cli.main", lambda: calls.append(command))
    monkeypatch.setattr(
        _docker_launcher,
        "_docker_available",
        lambda: pytest.fail("non-serve commands must not inspect Docker"),
    )
    monkeypatch.setattr(
        _docker_launcher,
        "_run_native",
        lambda: pytest.fail("non-serve commands must not start the MCP server"),
    )
    monkeypatch.setattr(sys, "argv", ["entroly", command])

    _docker_launcher.launch()

    assert calls == [command]


def test_docker_launcher_keeps_serve_as_the_only_docker_command(monkeypatch) -> None:
    monkeypatch.delenv("ENTROLY_NO_DOCKER", raising=False)
    monkeypatch.setattr(_docker_launcher.os.path, "exists", lambda _path: False)
    monkeypatch.setattr(_docker_launcher, "_docker_available", lambda: False)
    # With the native engine installed, serve runs natively; the exit-1 path
    # under test is the one where neither the engine nor Docker is available.
    monkeypatch.setattr(_docker_launcher, "_native_engine_ready", lambda: False)
    monkeypatch.setattr(sys, "argv", ["entroly", "serve"])

    with pytest.raises(SystemExit) as exc:
        _docker_launcher.launch()

    assert exc.value.code == 1


def test_docker_image_defaults_to_installed_version(monkeypatch) -> None:
    monkeypatch.delenv("ENTROLY_DOCKER_IMAGE", raising=False)

    assert _docker_launcher._docker_image() == (
        f"ghcr.io/juyterman1000/entroly:{__version__}"
    )
    assert not _docker_launcher._docker_image().endswith(":latest")


def test_docker_image_allows_explicit_operator_override(monkeypatch) -> None:
    override = "registry.example.test/entroly@sha256:" + "a" * 64
    monkeypatch.setenv("ENTROLY_DOCKER_IMAGE", override)

    assert _docker_launcher._docker_image() == override


def test_docker_pull_ttl_falls_back_when_env_is_invalid(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("ENTROLY_PULL_TTL", "not-an-int")
    monkeypatch.setattr(_docker_launcher, "_PULL_CACHE_FILE", tmp_path / ".last_pull_ts")

    assert _docker_launcher._should_pull() is True


def test_docker_timeout_falls_back_when_env_is_invalid(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    def fake_run(cmd, check=False, timeout=None):
        calls.append({"cmd": cmd, "check": check, "timeout": timeout})

        class Result:
            returncode = 0

        return Result()

    monkeypatch.setenv("ENTROLY_DOCKER_TIMEOUT", "not-an-int")
    monkeypatch.delenv("ENTROLY_DOCKER_IMAGE", raising=False)
    monkeypatch.delenv("ENTROLY_NO_DOCKER", raising=False)
    monkeypatch.setattr(_docker_launcher.os.path, "exists", lambda _path: False)
    monkeypatch.setattr(_docker_launcher, "_docker_available", lambda: True)
    # The container path is taken only when the native engine is missing.
    monkeypatch.setattr(_docker_launcher, "_native_engine_ready", lambda: False)
    monkeypatch.setattr(_docker_launcher, "_pull_image", lambda: None)
    monkeypatch.setattr(_docker_launcher.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["entroly", "serve"])

    with pytest.raises(SystemExit) as exc:
        _docker_launcher.launch()

    assert exc.value.code == 0
    assert len(calls) == 1
    assert calls[0]["check"] is False
    assert calls[0]["timeout"] is None
    cmd = calls[0]["cmd"]
    assert isinstance(cmd, list)
    assert cmd[:4] == ["docker", "run", "--rm", "-i"]
    assert f"ghcr.io/juyterman1000/entroly:{__version__}" in cmd
    assert "ghcr.io/juyterman1000/entroly:latest" not in cmd
    assert cmd[-1] == "serve"
