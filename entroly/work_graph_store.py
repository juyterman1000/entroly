"""Retired durable Work Graph facade; graph mathematics is in work_graph."""
from __future__ import annotations

from typing import Any

DEFAULT_LOCK_TIMEOUT_SECONDS = 5.0
DEFAULT_STALE_LOCK_SECONDS = 120.0
DEFAULT_LOCK_SETTLE_SECONDS = 1.0
DEFAULT_MAX_STATE_BYTES = 64 * 1024 * 1024

class WorkGraphStoreError(RuntimeError):
    pass

class WorkGraphLockTimeout(WorkGraphStoreError):
    pass

class WorkGraphStateError(WorkGraphStoreError):
    pass

def continuation_outstanding_refs(view: dict[str, Any]) -> list[str]:
    """Select bounded durable references for a continuation proof.

    Explicitly recorded outstanding work comes first: it is the one reference
    that states what the next agent should *do*, rather than where previous work
    happened. It was omitted here only because ``resume`` did not project it --
    the attribute was stored on the workstream node and never read back -- which
    is why the fallback chain below used to start at changed paths.

    Changed paths and failures remain the next most actionable references. A
    clean explicitly claimed task has none of the three, so its stable task IDs
    are the evidence-backed fallback that prevents a valid handoff from becoming
    an empty, non-resumable proof.
    """
    def string_values(value: Any) -> list[str]:
        return value if isinstance(value, list) else []

    selected = view.get("selected_workstream")
    task_ids = selected.get("task_ids", []) if isinstance(selected, dict) else []
    values = [
        *string_values(view.get("outstanding_work")),
        *string_values(view.get("current_worktree_changed_paths")),
        *string_values(view.get("changed_paths")),
        *string_values(view.get("failures")),
        *string_values(task_ids),
    ]
    refs: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            continue
        ref = value.strip()
        if ref and ref not in seen:
            seen.add(ref)
            refs.append(ref)
    return refs


class WorkGraphStore:
    """No graph history is stored or recovered, even when legacy options are passed."""

    __slots__ = ()

    def __init__(self, *args: Any, **kwargs: Any):
        pass

    @classmethod
    def for_repository(cls, *args: Any, **kwargs: Any) -> WorkGraphStore:
        return cls()

    def _removed(self, *args: Any, **kwargs: Any) -> Any:
        raise WorkGraphStoreError(
            "Durable Work Graph storage has been removed; use an explicit caller-owned WorkGraph"
        )

    lock = _removed
    load = _removed
    save = _removed
    submit_observation = _removed
    submit_repository_observation = _removed
    update_repository = _removed
    claim_work = _removed
    coordination = _removed
    resume = _removed
    record_context_receipt = _removed
    record_memory = _removed
    record_execution_chain = _removed
    continuation_proof = _removed
    reconstructed_continuation_proof = _removed
    handoff = _removed

__all__ = ["continuation_outstanding_refs", "WorkGraphLockTimeout", "WorkGraphStateError", "WorkGraphStore", "WorkGraphStoreError"]
