"""Removed checkpoint storage cannot collide, overwrite or replay."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from entroly.checkpoint import CheckpointManager, PersistenceRemovedError


def test_parallel_managers_never_write_or_read_existing_files(tmp_path):
    legacy = tmp_path / "ckpt_synthetic.json.gz"
    legacy.write_bytes(b"synthetic historical data")

    def attempt(i):
        manager = CheckpointManager(tmp_path, auto_interval=1, instance_id=str(i))
        assert manager.should_auto_checkpoint() is False
        with pytest.raises(PersistenceRemovedError):
            manager.save([], {}, {}, 0, {"task": "synthetic"})
        assert manager.load_latest() is None
        assert manager.load_by_id("ckpt_synthetic") is None
        assert manager.find_relevant("synthetic") is None
        assert manager.list_checkpoints() == []
        assert manager.stats()["total_checkpoints"] == 0

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(attempt, range(16)))
    assert list(tmp_path.iterdir()) == [legacy]
    assert legacy.read_bytes() == b"synthetic historical data"
