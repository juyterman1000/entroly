"""Exercise release source recovery against real temporary Git histories."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("scenario", ["retry", "new", "docker", "foreign", "wrong_version"])
def test_release_source_is_immutable_and_canonical(tmp_path: Path, scenario: str) -> None:
    bash = (
        str(Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe")
        if os.name == "nt"
        else shutil.which("bash")
    )
    if not bash or not Path(bash).exists():
        pytest.skip("Git Bash is required to execute the production release resolver")
    if sys.version_info < (3, 11):
        pytest.skip("The release workflow runs Python 3.12 and uses tomllib")

    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-b", "main")
    git("config", "user.name", "Release test")
    git("config", "user.email", "release@example.invalid")
    git("remote", "add", "origin", tmp_path.as_posix())
    metadata = tmp_path / "pyproject.toml"
    metadata.write_text('[project]\nversion = "1.0.92"\n', encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "Released source")
    original = git("rev-parse", "HEAD")
    if scenario == "foreign":
        git("checkout", "-b", "unmerged")
    if scenario == "wrong_version":
        metadata.write_text('[project]\nversion = "1.0.91"\n', encoding="utf-8")
        git("add", ".")
        git("commit", "-m", "Wrong package version")
    if scenario == "foreign":
        (tmp_path / "foreign").write_text("unmerged", encoding="utf-8")
        git("add", ".")
        git("commit", "-m", "Outside canonical history")
    if scenario != "new":
        git("tag", "entroly-v1.0.92")
    if scenario == "foreign":
        git("checkout", "main")
    # A publishing workflow fix lands after the source was released.
    metadata.write_text('[project]\nversion = "1.0.92"\n', encoding="utf-8")
    (tmp_path / "workflow-fix").write_text("OIDC", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "Fix publication workflow")
    current = git("rev-parse", "HEAD")
    before_tags = git("show-ref", "--tags") if scenario != "new" else ""

    workflow = (ROOT / ".github/workflows/entroly-publish.yml").read_text(encoding="utf-8")
    resolver = workflow.split('          SOURCE_SHA="$GITHUB_SHA"\n', 1)[1].split(
        '\n          echo "source_sha=$SOURCE_SHA" >> "$GITHUB_OUTPUT"', 1
    )[0]
    script = 'set -euo pipefail\nSOURCE_SHA="$GITHUB_SHA"\n' + textwrap.dedent(resolver)
    script += '\necho "source_sha=$SOURCE_SHA" >> "$GITHUB_OUTPUT"\n'
    output = tmp_path / "output"
    env = os.environ.copy()
    env.update(
        GITHUB_SHA=current,
        GITHUB_OUTPUT=output.as_posix(),
        VERSION="1.0.92",
        SHOULD_PUBLISH="false" if scenario == "docker" else "true",
        PATH=str(Path(sys.executable).parent) + os.pathsep + env["PATH"],
    )
    result = subprocess.run([bash, "-c", script], cwd=tmp_path, env=env, text=True, capture_output=True)
    if scenario in {"foreign", "wrong_version"}:
        assert result.returncode != 0, result.stdout + result.stderr
        assert not output.exists()
    else:
        assert result.returncode == 0, result.stdout + result.stderr
        expected = original if scenario == "retry" else current
        assert output.read_text().strip() == f"source_sha={expected}"
    after_tags = git("show-ref", "--tags") if scenario != "new" else ""
    assert after_tags == before_tags
