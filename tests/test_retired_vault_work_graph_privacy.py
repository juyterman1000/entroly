"""Retired vault and graph adapters must not even inspect legacy files."""
from pathlib import Path

import pytest

from entroly.vault import VaultConfig, VaultManager, VaultStorageRemovedError, vault_readiness
from entroly.vault_time import BeliefLedger, LedgerIntegrityError
from entroly.vault_hygiene import VaultHygiene
from entroly.work_graph_store import WorkGraphStore, WorkGraphStoreError


def test_storage_adapters_fail_closed_without_io(tmp_path, monkeypatch):
    old = tmp_path / "state.json"
    old.write_text("synthetic historical content", encoding="utf-8")
    def deny(*args, **kwargs):
        pytest.fail("retired adapter attempted I/O")
    with monkeypatch.context() as mp:
        for name in ("mkdir", "open", "read_text", "write_text", "glob", "rglob", "stat", "unlink"):
            mp.setattr(Path, name, deny)
        vault = VaultManager(VaultConfig(base_path=str(tmp_path)))
        assert vault.ensure_structure()["status"] == "removed"
        assert vault.read_belief("synthetic") is None
        assert not vault.list_beliefs()
        assert not vault_readiness(tmp_path)["ready"]
        with pytest.raises(VaultStorageRemovedError):
            vault.write_belief(object())
        with pytest.raises(VaultStorageRemovedError):
            vault.write_action("synthetic", "private")
        ledger = BeliefLedger(tmp_path)
        assert ledger.verify_chain()["status"] == "removed"
        with pytest.raises(LedgerIntegrityError):
            ledger.timeline("synthetic")
        with pytest.raises(LedgerIntegrityError):
            ledger.record(object())
        assert VaultHygiene(tmp_path).scan()["status"] == "removed"
        store = WorkGraphStore.for_repository(tmp_path, root=tmp_path)
        for method, args in [(store.load, ()), (store.save, (object(),)),
                             (store.update_repository, (tmp_path,)),
                             (store.submit_observation, ({},))]:
            with pytest.raises(WorkGraphStoreError):
                method(*args)
    assert list(tmp_path.iterdir()) == [old]
    assert old.read_text(encoding="utf-8") == "synthetic historical content"
