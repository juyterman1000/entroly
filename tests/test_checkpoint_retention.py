"""Persistent retention and peer discovery are retired, not merely disabled."""
from pathlib import Path

import pytest

from entroly.checkpoint import CheckpointManager, PersistenceRemovedError


def test_checkpoint_manager_never_creates_or_discovers_storage(tmp_path, monkeypatch):
    target = tmp_path / "never-created"
    def deny(*args, **kwargs):
        pytest.fail("checkpoint compatibility boundary attempted filesystem I/O")
    with monkeypatch.context() as mp:
        for name in ("mkdir", "glob", "read_bytes", "read_text", "write_bytes", "write_text", "stat", "unlink"):
            mp.setattr(Path, name, deny)
        manager = CheckpointManager(target, auto_interval=1, peer_retention_seconds=1)
        for _ in range(20):
            assert not manager.should_auto_checkpoint()
        with pytest.raises(PersistenceRemovedError):
            manager.save([], {}, {}, 0)
        assert manager.load_latest() is None
        assert manager.find_relevant("synthetic") is None
        assert manager.list_checkpoints() == []
        assert manager.merge_from_peers([{"fragment_id": "local"}]) == [{"fragment_id": "local"}]
        assert manager.stats()["total_checkpoints"] == 0
    assert not target.exists()


def test_explicit_decay_math_is_preserved(tmp_path):
    manager = CheckpointManager(tmp_path)
    recent = {"fragment_id": "recent", "turn_last_accessed": 999}
    ancient = {"fragment_id": "ancient", "turn_last_accessed": 0}
    assert manager.apply_ebbinghaus_decay([recent, ancient], 1000) == [recent]
