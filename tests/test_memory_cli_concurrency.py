"""Independent transient memory instances must not share entries or write files."""
from concurrent.futures import ThreadPoolExecutor

from entroly.memory import MemoryOS


def test_concurrent_transient_instances_are_isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    def run(index):
        mem = MemoryOS()
        text = f"synthetic isolated fixture number {index}"
        mem.remember(text)
        entries = mem.snapshot()["entries"]
        assert len(entries) == 1
        assert entries[0]["content"] == text

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(8)))
    assert MemoryOS().stats()["total_entries"] == 0
    assert not list(tmp_path.iterdir())
