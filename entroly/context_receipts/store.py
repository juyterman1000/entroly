"""Retired implicit artifact store. Explicit receipt computation remains available."""
from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_STORE = Path(".entroly") / "receipts"
DEFAULT_INDEX = DEFAULT_STORE / "index.json"

class ReceiptStorageRemovedError(RuntimeError):
    pass

def _removed(*args: Any, **kwargs: Any) -> Any:
    raise ReceiptStorageRemovedError("Receipt artifact storage has been removed")

resolve_store = _removed
default_index_path = _removed
latest_pointer_path = _removed
ensure_store = _removed
write_json = _removed
read_json = _removed
write_text = _removed
default_receipt_path = _removed
default_report_path = _removed
set_latest_receipt = _removed

def latest_receipt_path(*args: Any, **kwargs: Any) -> None:
    return None
