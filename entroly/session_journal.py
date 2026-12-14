"""Retired session journal. No host tool events are retained."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "JournalEvent",
    "Recall",
    "journal_path",
    "record_event",
    "recall",
    "forget_session",
    "prune_journal",
]

SCHEMA = "entroly.session-journal.v1"

# One line per tool call. Bound the parts that a hostile or merely verbose
# payload could inflate; the identifying head is what retrieval needs.
MAX_TARGET_CHARS = 200
MAX_DETAIL_CHARS = 280

# Read bound. A journal is append-only, so retrieval must not grow without
# limit as a session runs long.
MAX_EVENTS_SCANNED = 20_000

# Apply retention from the write path once the file reaches this size. A
# retention window nothing invokes is not a retention window.
PRUNE_EVERY_BYTES = 256 * 1024

# How close in time two identical adjacent events must be to be treated as one
# call recorded twice rather than the same work done twice. See
# _collapse_redelivered for why this cannot be an equality test on ts.
DEDUP_WINDOW_SECONDS = 2.0

# Longest run of identical adjacent events that redelivery can explain. A host
# fans a call out once per matching hook registration, and that count is small:
# the measured case was two, reaching four only because the call was retried.
# A longer run is not fan-out, so it is left alone -- an agent that really did
# touch one file twenty times in a burst keeps all twenty. The bound errs
# toward keeping data, because collapsing real work is the worse failure.
MAX_REDELIVERY_RUN = 8

_KINDS = frozenset({"edit", "command", "error", "decision", "read", "search", "other"})

# Paths and commands carry their meaning in their parts. See JournalEvent.searchable.
_IDENTIFIER_SPLIT = re.compile(r"[^A-Za-z0-9]+")

# Shell setup is not what the call did. A multi-line invocation flattens into
# one target string, so a leading `cd <repo>` and a few `export`s push the
# actual command past MAX_TARGET_CHARS: measured on a real session, 83% of
# targets hit the cap and 61 of 69 began with the same `cd` prefix, leaving the
# ranker scoring boilerplate that every event shares. See _salient_command.
_SEGMENT_SPLIT = re.compile(r"\n|&&|\|\||;")
_PREAMBLE_VERBS = frozenset(
    {"cd", "export", "set", "unset", "source", ".", "pushd", "popd"}
)
_ENV_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


@dataclass(frozen=True)
class JournalEvent:
    """One recorded action. ``detail`` is a head, never a full payload."""

    ts: float
    kind: str
    tool: str
    target: str
    status: str
    detail: str = ""
    session: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "ts": round(self.ts, 3),
            "kind": self.kind,
            "tool": self.tool,
            "target": self.target,
            "status": self.status,
            "detail": self.detail,
            "session": self.session,
        }

    def searchable(self) -> str:
        """Text the ranker sees, with identifiers split into their parts.

        The shared tokenizer matches a whole path as one token, so
        ``entroly/checkpoint_relevance.py`` is a single term and a query for
        "checkpoint" scores zero against it. Measured: a journal containing
        that exact file returned ``matched=0`` for "checkpoint".

        Splitting is done here rather than in the tokenizer because that
        tokenizer is shared with evidence location, where a path *is* the unit
        and splitting it would change ranking for every caller. The raw form is
        kept alongside the parts so an exact-path query still matches exactly.
        """
        parts = [self.tool, self.status]
        for token in (self.target, self.detail):
            if token:
                parts.append(_expand_identifiers(token))
        return " ".join(part for part in parts if part)


@dataclass(frozen=True)
class Recall:
    """Ranked events, plus what was left out.

    ``withheld`` is not decoration. A caller that receives five events cannot
    otherwise tell whether five matched or five hundred did.
    """

    events: tuple[JournalEvent, ...] = ()
    matched: int = 0
    withheld: int = 0
    scanned: int = 0
    truncated_scan: bool = False
    reason: str = ""
    notes: tuple[str, ...] = field(default_factory=tuple)
    redelivered_collapsed: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "events": [event.as_dict() for event in self.events],
            "matched": self.matched,
            "withheld": self.withheld,
            "scanned": self.scanned,
            "truncated_scan": self.truncated_scan,
            "reason": self.reason,
            "notes": list(self.notes),
            "redelivered_collapsed": self.redelivered_collapsed,
        }


def journal_path(entroly_dir: str | Path | None = None) -> Path:
    root = Path(
        entroly_dir or os.environ.get("ENTROLY_DIR") or (Path.home() / ".entroly")
    )
    return root / "session_journal.jsonl"


def _bounded(value: object, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[:limit] + "..."


def _expand_identifiers(text: str) -> str:
    """Return ``text`` plus the parts of any compound identifier in it.

    The shared tokenizer treats ``entroly/checkpoint_relevance.py`` as one
    term, so both sides of the comparison have to be expanded the same way.
    The raw form is kept so an exact-path query still scores highest.
    """
    parts = [text]
    for piece in _IDENTIFIER_SPLIT.split(text):
        if len(piece) > 2:
            parts.append(piece)
    return " ".join(parts)


def _salient_command(raw: object) -> str:
    """Return the part of a shell invocation that says what it did.

    ``cd``, ``export`` and bare ``VAR=value`` segments position a command; they
    are not the command. Dropping them is not cosmetic: the target is bounded
    to MAX_TARGET_CHARS, so a long preamble truncates away the verb that
    retrieval needs, and every event in the session then shares a long common
    prefix that BM25 scores as if it were signal.

    If a call is *only* setup -- ``cd somewhere`` on its own -- the original is
    kept, because an empty target is worse than a boilerplate one.
    """
    text = str(raw or "")
    if not text.strip():
        return ""
    segments = [segment.strip() for segment in _SEGMENT_SPLIT.split(text)]
    segments = [segment for segment in segments if segment]
    salient = []
    for segment in segments:
        words = segment.split()
        # `VAR=value cmd args` runs cmd. Strip the assignments, keep the
        # command -- dropping the whole segment would lose the verb.
        while words and _ENV_ASSIGNMENT.match(words[0]):
            words = words[1:]
        if not words:
            continue
        if words[0] in _PREAMBLE_VERBS:
            continue
        salient.append(" ".join(words))
    return " ".join(salient or segments)


def _safe_target(raw: object) -> str:
    """Classify a path before it becomes a durable record.

    A filename can itself be the secret -- ``.env.production``,
    ``id_rsa``, ``credentials.json``. The Work Graph already owns that
    judgement, so this defers to it rather than inventing a second rule, and
    substitutes a stable opaque id when a path must not be written down.
    """
    text = _bounded(raw, MAX_TARGET_CHARS)
    if not text:
        return ""
    try:
        from .work_graph_path_policy import classify, sensitive_id

        # The vocabulary is ordinary / sensitive / generated, not a boolean. An
        # earlier draft tested against "allowed", which matches none of them, so
        # every path was redacted -- including ordinary source files. Retrieval
        # then had no target text left to rank on and matched only error
        # details. Only "sensitive" is withheld; sensitive_id already carries
        # its own prefix, so it is returned as-is rather than wrapped again.
        disposition, _reason = classify(text)
        if disposition == "sensitive":
            return f"[{sensitive_id(text)}]"
    except Exception:
        # If the policy cannot be consulted, do not guess that a path is safe.
        return "[unclassified]"
    return text


def _classify_call(
    tool: str, status: str, target: str, detail: str
) -> str:
    lowered = tool.casefold()
    # Any non-ok status is an error. An earlier draft compared against the
    # literal "error" while record_from_hook_payload writes "exit:1", so the
    # single most valuable event kind -- a failing command, which is the
    # clearest statement of where the frontier is -- was never labelled and
    # kinds=["error"] returned nothing.
    if status and status != "ok":
        return "error"
    if lowered in {"edit", "write", "notebookedit", "multiedit"}:
        return "edit"
    if lowered in {"bash", "shell", "run"}:
        return "command"
    if lowered in {"read", "smart_read", "read_source_file"}:
        return "read"
    if lowered in {"grep", "glob", "search"}:
        return "search"
    if lowered in {"todowrite", "checkpoint_state"}:
        return "decision"
    return "other"


def record_event(*args: Any, **kwargs: Any) -> bool:
    return False


def _collapse_redelivered(
    rows: list[JournalEvent],
) -> tuple[list[JournalEvent], int]:
    """Collapse one tool call that was recorded more than once.

    A host fans a single tool call out to every matching hook registration, and
    those registrations can overlap across scopes. Measured on a real session:
    Entroly's own onboarding writes a user-scope hook matching ``Bash`` while a
    repository that ships its own matches ``Bash|Read|Edit|...``, so both fire
    and every Bash call was appended twice -- 12 byte-identical lines out of 84,
    one call recorded four times after a retry. Eight of the eight slots a
    caller asked for held three distinct commands.

    The journal stays faithful to what it received; retrieval reports distinct
    work. Identity is content plus adjacency plus a short window, deliberately
    *not* ``ts``: ``time.time()`` returned 8 distinct values across 200,000
    calls on the measured host, so a timestamp cannot tell two deliveries of
    one call from two calls. Requiring adjacency and a 2-second window keeps a
    command deliberately re-run later as two events, which it is.
    """
    def identity(event: JournalEvent) -> tuple[str, ...]:
        return (event.kind, event.tool, event.target, event.status, event.detail)

    kept: list[JournalEvent] = []
    collapsed = 0
    index = 0
    while index < len(rows):
        head = rows[index]
        run = index + 1
        while (
            run < len(rows)
            and identity(rows[run]) == identity(head)
            and abs(rows[run].ts - rows[run - 1].ts) <= DEDUP_WINDOW_SECONDS
        ):
            run += 1
        length = run - index
        if 1 < length <= MAX_REDELIVERY_RUN:
            kept.append(head)
            collapsed += length - 1
        else:
            # Either a single event, or a run too long for fan-out to explain.
            kept.extend(rows[index:run])
        index = run
    return kept, collapsed


def _read_events(*args: Any, **kwargs: Any):
    return [], False, 0


def recall(*args: Any, **kwargs: Any) -> Recall:
    return Recall(reason="journal_removed")


def forget_session(*args: Any, **kwargs: Any) -> bool:
    # No automatic access or deletion of historical artifacts.
    return False


def prune_journal(*args: Any, **kwargs: Any) -> dict[str, Any]:
    return {"status": "removed", "historical_files_touched": False}


def record_from_hook_payload(*args: Any, **kwargs: Any) -> bool:
    return False


def _iter_dicts(events: Iterable[JournalEvent]) -> list[dict[str, Any]]:
    return [event.as_dict() for event in events]
