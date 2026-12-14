"""Fresh engine instances never load or save a prior engine's index."""
import pytest

from entroly.checkpoint import PersistenceRemovedError
from entroly.config import EntrolyConfig
from entroly.engine import EntrolyEngine


@pytest.mark.parametrize("legacy_flag", [True, False])
def test_old_persistence_flag_cannot_reenable_storage(tmp_path, legacy_flag):
    state = tmp_path / "legacy"
    state.mkdir()
    index = state / "index.json.gz"
    index.write_bytes(b"synthetic legacy index")
    config = EntrolyConfig(checkpoint_dir=state, use_persistent_index=legacy_flag,
                           auto_checkpoint_interval=1)
    engine = EntrolyEngine(config)
    assert engine.wait_until_warm(0)
    engine.ingest_fragment("synthetic local source evidence", source="synthetic.py")
    assert engine.persist_index()["status"] == "disabled"
    with pytest.raises(PersistenceRemovedError):
        engine.checkpoint()
    assert engine.resume()["status"] == "disabled"
    fresh = EntrolyEngine(config)
    assert fresh.wait_until_warm(0)
    if fresh._use_rust:
        assert fresh._rust.fragment_count() == 0
    else:
        assert not fresh._fragments
    assert list(state.iterdir()) == [index]
    assert index.read_bytes() == b"synthetic legacy index"
