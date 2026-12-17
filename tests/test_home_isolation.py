"""The suite must never read or write the developer's real home directory."""

from __future__ import annotations

import os
from pathlib import Path


def _inside(path: Path, base: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def test_home_and_state_dir_point_into_pytest_temp(tmp_path_factory):
    base = tmp_path_factory.getbasetemp()
    assert _inside(Path.home(), base)
    assert _inside(Path(os.environ["USERPROFILE"]), base)
    assert _inside(Path(os.environ["ENTROLY_DIR"]), base)


def test_cli_state_dir_resolved_at_import_is_isolated(tmp_path_factory):
    import entroly.cli as cli

    base = tmp_path_factory.getbasetemp()
    assert _inside(cli._ENTROLY_DIR, base)
    assert _inside(cli._FIRST_RUN_MARKER, base)
