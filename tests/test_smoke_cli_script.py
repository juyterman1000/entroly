"""scripts/smoke_cli.sh must count every failing command and exit non-zero."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "smoke_cli.sh"

pytestmark = pytest.mark.skipif(
    os.name == "nt" or not shutil.which("bash") or not shutil.which("timeout"),
    reason="needs bash and coreutils timeout",
)


def _run_with_fake_entroly(tmp_path: Path, body: str) -> subprocess.CompletedProcess:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake = fake_bin / "entroly"
    fake.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8")
    fake.chmod(0o755)
    env = {
        **os.environ,
        "PATH": os.pathsep.join([str(fake_bin), os.environ.get("PATH", "")]),
        "TMPDIR": str(tmp_path),
    }
    return subprocess.run(
        ["bash", str(SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_failing_batch_is_counted_and_fails_the_script(tmp_path: Path) -> None:
    result = _run_with_fake_entroly(
        tmp_path, 'if [ "$1" = batch ]; then exit 3; fi\nexit 0\n'
    )

    assert "FAIL:    1" in result.stdout
    assert "  - batch" in result.stdout
    assert result.returncode == 1


def test_batch_still_reads_its_stdin_and_clean_run_exits_zero(tmp_path: Path) -> None:
    result = _run_with_fake_entroly(
        tmp_path,
        'if [ "$1" = batch ]; then read -r line; [ "$line" = test ] || exit 9; fi\n'
        "exit 0\n",
    )

    assert "FAIL:    0" in result.stdout
    assert result.returncode == 0, result.stdout
