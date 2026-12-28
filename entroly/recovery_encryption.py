"""Optional authenticated encryption for file-backed Python recovery stores."""
from __future__ import annotations

import os
import stat
from pathlib import Path

HEADER = "entroly-recovery-fernet-v1\n"


def keyring():
    """Load a private mounted file once per store. The first key encrypts."""
    configured = os.environ.get("ENTROLY_RECOVERY_KEY_FILE")
    if configured is None:
        return None
    path = Path(configured)
    if not path.is_absolute() or path.is_symlink():
        raise ValueError("Recovery key file must be an absolute, non-symlink path")
    try:
        from cryptography.fernet import Fernet, MultiFernet
    except ImportError:
        raise ValueError("Recovery encryption requires the cryptography package") from None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as handle:
        meta = os.fstat(handle.fileno())
        if not stat.S_ISREG(meta.st_mode) or (
            os.name == "posix" and (meta.st_uid != os.geteuid() or meta.st_mode & 0o077)
        ):
            raise ValueError("Recovery key file must be private and owned by this account")
        data = handle.read(4097)
    keys = data.splitlines()
    if len(data) > 4096 or not 1 <= len(keys) <= 8 or any(len(k) != 44 for k in keys):
        raise ValueError("Expected one to eight Fernet keys, one per line")
    try:
        return MultiFernet([Fernet(k) for k in keys])
    except ValueError:
        raise ValueError("Invalid recovery key file") from None


def seal(text: str, ring) -> str:
    if ring is None:
        return text
    return HEADER + ring.encrypt(text.encode("utf-8")).decode("ascii")


def unseal(text: str, ring) -> str:
    if not text.startswith(HEADER):
        if ring is not None:
            raise ValueError("Encryption required. Use a separate store for plaintext data")
        return text
    if ring is None:
        raise ValueError("Encrypted recovery store requires ENTROLY_RECOVERY_KEY_FILE")
    from cryptography.fernet import InvalidToken

    try:
        return ring.decrypt(text[len(HEADER):].encode("ascii")).decode("utf-8")
    except (InvalidToken, UnicodeError):
        raise ValueError("Recovery store authentication failed") from None
