"""The pre-push hook must block a push when a gated check fails."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / "scripts" / "git-hooks" / "pre-push"

pytestmark = pytest.mark.skipif(
    os.name == "nt" or not shutil.which("bash") or not shutil.which("git"),
    reason="needs bash and git",
)


def _fake_tool(directory: Path, name: str, body: str) -> None:
    tool = directory / name
    tool.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    tool.chmod(0o755)


def test_failing_cargo_tests_block_the_push_despite_tail(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "entroly-core").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    _fake_tool(fake_bin, "ruff", "exit 0\n")
    _fake_tool(
        fake_bin,
        "cargo",
        'if [ "$1" = test ]; then echo "test result: FAILED"; exit 101; fi\n'
        "exit 0\n",
    )
    tool_dirs = {
        str(Path(shutil.which(name)).parent) for name in ("bash", "git", "tail")
    }
    env = {
        **os.environ,
        "PATH": os.pathsep.join([str(fake_bin), *sorted(tool_dirs)]),
    }

    result = subprocess.run(
        ["bash", str(HOOK)],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert "cargo test --lib (entroly-core) FAILED" in result.stdout
