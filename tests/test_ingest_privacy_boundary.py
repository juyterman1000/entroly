"""Indexing must not copy secrets into the receipt store, nor into git.

`entroly ingest .` used to read every supported file under the directory,
including files the project's .gitignore keeps out of history, and wrote their
full text into `.entroly/receipts/index.json`. That directory was not ignored,
so the next `git add -A` would have committed the copy.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

from entroly.context_receipts import ingest as ingest_module
from entroly.context_receipts import store
from entroly.context_receipts.ingest import (
    IgnoredFileCheckError,
    ingest_documents,
    read_documents_from_path,
)

CANARY = "ENTROLY-PRIVACY-CANARY-7f3a"
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
             "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"},
    ).stdout


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / "secrets").mkdir(parents=True)
    (root / "app.py").write_text("def retry_loop():\n    return 1\n", encoding="utf-8")
    (root / "secrets" / "prod.py").write_text(f'password = "{CANARY}"\n', encoding="utf-8")
    (root / "notes.md").write_text(f"ignored note {CANARY}\n", encoding="utf-8")
    (root / ".gitignore").write_text("secrets/\nnotes.md\n", encoding="utf-8")
    return root


@needs_git
def test_walk_skips_files_git_ignores(tmp_path):
    root = _project(tmp_path)
    _git(root, "init", "-q")
    names = {Path(name).relative_to(root).as_posix() for name, _ in read_documents_from_path(root)}
    assert "app.py" in names
    assert "secrets/prod.py" not in names
    assert "notes.md" not in names


@needs_git
def test_tracked_file_matching_an_ignore_pattern_is_still_indexed(tmp_path):
    root = _project(tmp_path)
    _git(root, "init", "-q")
    _git(root, "add", "-f", "notes.md")
    names = {Path(name).name for name, _ in read_documents_from_path(root)}
    assert "notes.md" in names  # already in history; ignoring it hides nothing


def test_conventional_secret_files_are_never_walked(tmp_path):
    root = tmp_path / "plain"  # no repository, so no .gitignore applies
    root.mkdir()
    (root / "app.py").write_text("x = 1\n", encoding="utf-8")
    for name in (".env", ".env.local", "server.pem", "id_rsa", ".npmrc"):
        (root / name).write_text(f"{CANARY}\n", encoding="utf-8")
    docs = read_documents_from_path(root)
    assert [Path(name).name for name, _ in docs] == ["app.py"]
    assert all(CANARY not in text for _, text in docs)


def test_naming_one_file_is_an_explicit_request(tmp_path):
    target = tmp_path / "README.md"
    target.write_text("hello\n", encoding="utf-8")
    assert [Path(n).name for n, _ in read_documents_from_path(target)] == ["README.md"]


@needs_git
def test_git_failure_inside_a_repository_reads_nothing(tmp_path, monkeypatch):
    root = _project(tmp_path)
    _git(root, "init", "-q")
    real_run = subprocess.run

    def failing_check_ignore(cmd, *args, **kwargs):
        if "check-ignore" in cmd:
            return subprocess.CompletedProcess(cmd, 128, b"", b"fatal: simulated")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(ingest_module.subprocess, "run", failing_check_ignore)
    with pytest.raises(IgnoredFileCheckError):
        read_documents_from_path(root)


@pytest.mark.parametrize("failure", ["refused", "missing"])
def test_repository_git_cannot_read_stops_the_walk(tmp_path, monkeypatch, failure):
    # A .git on disk means ignore rules exist. When git refuses the repository
    # (its "dubious ownership" check exits 128) or is not installed, those rules
    # are unknown, so the walk must stop rather than index ignored files.
    root = _project(tmp_path)
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    def broken_git(cmd, *args, **kwargs):
        if failure == "missing":
            raise FileNotFoundError(2, "No such file or directory", "git")
        return subprocess.CompletedProcess(
            cmd, 128, "", "fatal: detected dubious ownership in repository"
        )

    monkeypatch.setattr(ingest_module.subprocess, "run", broken_git)
    with pytest.raises(IgnoredFileCheckError, match="git repository"):
        read_documents_from_path(root)


def test_folder_without_a_repository_is_read_when_git_is_missing(tmp_path, monkeypatch):
    root = tmp_path / "plain"
    root.mkdir()
    (root / "app.py").write_text("def retry_loop():\n    return 1\n", encoding="utf-8")

    def missing_git(cmd, *args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "git")

    monkeypatch.setattr(ingest_module, "_enclosing_git_marker", lambda _root: None)
    monkeypatch.setattr(ingest_module.subprocess, "run", missing_git)
    assert [Path(p).name for p, _ in read_documents_from_path(root)] == ["app.py"]


@needs_git
def test_store_ignores_itself_and_is_private(tmp_path, monkeypatch):
    root = _project(tmp_path)
    _git(root, "init", "-q")
    monkeypatch.chdir(root)
    index = ingest_documents(read_documents_from_path(root))
    path = store.write_json(store.default_index_path(), index.to_dict())

    assert CANARY not in path.read_text(encoding="utf-8")
    assert (root / ".entroly" / ".gitignore").read_text(encoding="utf-8").strip().endswith("*")
    status = _git(root, "status", "--porcelain", "--untracked-files=all")
    assert ".entroly" not in status
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_a_bare_dot_git_folder_is_not_a_repository(tmp_path):
    # An empty .git folder (a fixture, a half-deleted clone) is not a repository
    # to git either, so no .gitignore applies and the folder is read as usual.
    root = tmp_path / "plain"
    (root / ".git").mkdir(parents=True)
    (root / "app.py").write_text("def retry_loop():\n    return 1\n", encoding="utf-8")
    assert [Path(p).name for p, _ in read_documents_from_path(root)] == ["app.py"]
