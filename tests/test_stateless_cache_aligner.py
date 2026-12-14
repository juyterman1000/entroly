"""Only explicit host assertions can authorize modeled cache reuse."""
import pytest

from entroly.cache_aligner import CacheAligner


def test_aligner_retains_no_context_or_client():
    aligner = CacheAligner()
    for index in range(100):
        assert aligner.align(f"synthetic-{index}", f"test context {index}") == (
            f"test context {index}", False)
    assert not hasattr(aligner, "__dict__")
    assert not hasattr(aligner, "_cache")
    assert aligner.stats()["active_clients"] == 0
    assert aligner.stats()["measurement_available"] is False
    assert aligner.align("synthetic-99", "test context 99") == ("test context 99", False)
    assert aligner.align("synthetic-99", "test context 99",
                         host_verified_same_context=True) == ("test context 99", True)
    with pytest.raises(ValueError):
        aligner.align("synthetic", "fixture", host_verified_same_context="true")
