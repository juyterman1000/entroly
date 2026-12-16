"""Regression checks for removal of the persistent memory CLI."""
from importlib.util import find_spec

import pytest

from entroly.memory import MemoryOS
from entroly.memory_fabric import MemoryFabric


def test_persistent_memory_cli_is_absent():
    assert find_spec("entroly.memory_cli") is None
    for cls in (MemoryOS, MemoryFabric):
        assert not hasattr(cls, "save")
        assert not hasattr(cls, "load")


def test_transient_scan_blocks_synthetic_secret(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mem = MemoryOS()
    result = mem.scan_safety("sk-" + "abcdefghijklmnopqrstuvwxyz123456")
    assert not result.allowed
    assert result.findings[0].kind == "openai_key"
    assert mem.stats()["total_entries"] == 0
    assert not list(tmp_path.iterdir())


def test_transient_remember_refuses_synthetic_secret(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mem = MemoryOS()
    with pytest.raises(ValueError, match="failed safety policy: aws_access_key"):
        mem.remember("deploy key " + "AKIAABCDEFGHIJKLMNOP")
    assert mem.stats()["total_entries"] == 0
    assert not list(tmp_path.iterdir())
