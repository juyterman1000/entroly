"""Multiple engine instances may reconcile locally, but cannot write an index."""
from concurrent.futures import ThreadPoolExecutor

from entroly.config import EntrolyConfig
from entroly.engine import EntrolyEngine


def test_concurrent_engines_do_not_create_index_files(tmp_path):
    state = tmp_path / "state"
    def run(i):
        engine = EntrolyEngine(EntrolyConfig(checkpoint_dir=state, use_persistent_index=True))
        engine.ingest_fragment(f"synthetic source evidence {i}", source=f"file:{i}.py")
        assert engine.persist_index()["status"] == "disabled"
        assert engine.resume()["status"] == "disabled"

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(8)))
    assert not state.exists()
