"""Shared test fixtures.

Every test gets its own HOME and Entroly state directory, so nothing the
product persists (value tracker, checkpoints, audit logs, welcome marker,
Claude Code hook settings) lands in the developer's real ``~/.entroly`` or
``~/.claude``. Tests that need a specific home still override these with
their own ``monkeypatch.setenv`` calls.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    state = home / ".entroly"
    # Keep download caches (tree-sitter grammars, tokenizers) at the real
    # location: they hold no Entroly state, and moving them with HOME makes
    # every test re-download them, or fail when offline.
    if not os.environ.get("XDG_CACHE_HOME"):
        monkeypatch.setenv("XDG_CACHE_HOME", str(Path.home() / ".cache"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("ENTROLY_DIR", str(state))

    # entroly.cli resolves its state directory once, at import time, which
    # happens during collection, before this fixture runs.
    cli = sys.modules.get("entroly.cli")
    if cli is not None:
        monkeypatch.setattr(cli, "_ENTROLY_DIR", state, raising=False)
        monkeypatch.setattr(
            cli, "_FIRST_RUN_MARKER", state / ".welcome_shown", raising=False,
        )
    return home
