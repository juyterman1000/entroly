"""Historical storage is unavailable; caller-supplied evidence can be verified."""
from pathlib import Path
import pytest
from entroly.ccr import get_ccr_store, RecoveryStorageRemovedError, capture_recoverable_fragments
from entroly.compression_retrieval_store import CompressionRetrievalStore, RecoveryStorageRemovedError as CompressionRemoved
from entroly.compression_retrieval_store_secure import CompressionRetrievalStore as SecureStore
from entroly.context_receipts.recover import load_recovery_bundle, save_recovery_bundle
from entroly.context_receipts import store
from entroly.session_journal import record_from_hook_payload, recall


def test_no_retired_recovery_or_journal_io(tmp_path, monkeypatch):
    legacy = tmp_path / "legacy.json"
    legacy.write_text("synthetic history", encoding="utf-8")
    def deny(*args, **kwargs):
        pytest.fail("historical storage I/O attempted")
    with monkeypatch.context() as mp:
        for name in ("mkdir", "open", "read_text", "write_text", "stat", "unlink"):
            mp.setattr(Path, name, deny)
        ccr = get_ccr_store()
        assert ccr is not get_ccr_store()
        with pytest.raises(RecoveryStorageRemovedError):
            ccr.store("synthetic", "original", "short")
        assert ccr.retrieve("synthetic") is None
        fragments = [{"variant": "reference", "retrieval_handle": "old"}]
        assert capture_recoverable_fragments(fragments, deny) == []
        assert fragments == [{"variant": "reference", "recoverable": False}]
        for cls in (CompressionRetrievalStore, SecureStore):
            instance = cls(legacy)
            with pytest.raises(CompressionRemoved):
                instance.put(original_text="synthetic", compressed_text="", receipt={})
            assert instance.get_receipt("old") is None
        assert load_recovery_bundle("cr_synthetic", tmp_path) is None
        with pytest.raises(RuntimeError, match="removed"):
            save_recovery_bundle("cr_synthetic", {}, tmp_path)
        with pytest.raises(store.ReceiptStorageRemovedError):
            store.read_json(legacy)
        assert not record_from_hook_payload({"tool_name": "synthetic"}, entroly_dir=tmp_path)
        assert recall(entroly_dir=tmp_path).reason == "journal_removed"
    assert list(tmp_path.iterdir()) == [legacy]
    assert legacy.read_text(encoding="utf-8") == "synthetic history"
