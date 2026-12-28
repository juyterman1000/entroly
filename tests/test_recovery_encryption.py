import os

import pytest

from entroly.codec import RecoveryStore
from entroly.compression_retrieval_store_secure import CompressionRetrievalStore

Fernet = pytest.importorskip("cryptography.fernet").Fernet


def configure(monkeypatch, folder, *keys):
    file = folder / "keyring"
    file.write_bytes(b"\n".join(keys))
    file.chmod(0o600)
    monkeypatch.setenv("ENTROLY_RECOVERY_KEY_FILE", str(file))
    return file


def test_authenticated_recovery_and_rotation(tmp_path, monkeypatch):
    old, new = Fernet.generate_key(), Fernet.generate_key()
    configure(monkeypatch, tmp_path, old)
    path = tmp_path / "store"
    ref = RecoveryStore(path).put("private marker\r\n")
    first = path.read_bytes()
    assert b"private marker" not in first
    assert RecoveryStore(path).get(ref) == "private marker\r\n"
    configure(monkeypatch, tmp_path, new, old)
    CompressionRetrievalStore(path).rotate_recovery_key()
    assert first != path.read_bytes()
    configure(monkeypatch, tmp_path, new)
    assert RecoveryStore(path).get(ref) == "private marker\r\n"
    configure(monkeypatch, tmp_path, old)
    with pytest.raises(ValueError, match="authentication failed"):
        RecoveryStore(path)


def test_no_silent_downgrade_or_plaintext_overwrite(tmp_path, monkeypatch):
    path = tmp_path / "store"
    RecoveryStore(path).put("original")
    initial = path.read_bytes()
    configure(monkeypatch, tmp_path, Fernet.generate_key())
    with pytest.raises(ValueError, match="Encryption required"):
        RecoveryStore(path)
    assert path.read_bytes() == initial
    sealed = tmp_path / "sealed"
    RecoveryStore(sealed).put("other")
    data = bytearray(sealed.read_bytes())
    data[60] ^= 1
    sealed.write_bytes(data)
    with pytest.raises(ValueError, match="authentication failed"):
        RecoveryStore(sealed)
    monkeypatch.delenv("ENTROLY_RECOVERY_KEY_FILE")
    with pytest.raises(ValueError, match="requires"):
        RecoveryStore(sealed)


def test_bad_key_configuration_fails_before_write(tmp_path, monkeypatch):
    file = configure(monkeypatch, tmp_path, b"invalid")
    with pytest.raises(ValueError):
        RecoveryStore(tmp_path / "store")
    if os.name == "posix":
        file.write_bytes(Fernet.generate_key())
        file.chmod(0o644)
        with pytest.raises(ValueError, match="private"):
            RecoveryStore(tmp_path / "store")
    assert not (tmp_path / "store").exists()
