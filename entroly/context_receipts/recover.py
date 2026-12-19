"""Lossless recovery of omitted Context Receipt fragments.

New receipts carry a SHA-256 digest of the exact UTF-8 fragment bytes. Recovery
checks the stored text against that receipt-owned digest and reports
``exact_utf8_bytes`` only when it matches. Older receipts remain readable through
their normalized-text fingerprint, but are explicitly labeled
``legacy_normalized_text`` because that scheme cannot distinguish CRLF from LF.

A requested chunk is resolved against the recovery bundle rather than against
the receipt's bounded ``omitted_context`` listing, and every outcome is named by
a status rather than by an empty list. See the addressability note above
:func:`_attested_digests`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, asdict
from pathlib import Path
import re
from typing import Any

from . import store as _store
from .models import ContextReceipt, byte_digest, text_fingerprint

RECOVERY_SCHEMA = "context-receipt.recovery.v2"
RECOVERY_SUFFIX = ".recovery.json"


def _dict_or_empty(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _list_of_mappings(value: object) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def _str_or_default(value: object, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


def _int_or_default(value: object, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _chunk_entries(value: object) -> dict[str, dict[str, Any]]:
    if not isinstance(value, Mapping):
        return {}
    return {
        str(chunk_id): dict(entry)
        for chunk_id, entry in value.items()
        if isinstance(entry, Mapping)
    }

# Statuses a caller can branch on. Only the first two ever carry text, and only
# ``recovered`` ever carries ``verified=True``.
STATUS_RECOVERED = "recovered"
STATUS_UNVERIFIED = "recovered_unverified"
STATUS_UNAVAILABLE = "unavailable"
STATUS_NOT_ADDRESSABLE = "not_addressable"
STATUS_NOT_OMITTED = "not_omitted"
STATUS_NOT_FOUND = "not_found"

RECOVERY_STATUSES = frozenset(
    {
        STATUS_RECOVERED,
        STATUS_UNVERIFIED,
        STATUS_UNAVAILABLE,
        STATUS_NOT_ADDRESSABLE,
        STATUS_NOT_OMITTED,
        STATUS_NOT_FOUND,
    }
)


@dataclass
class RecoveredChunk:
    """One recovered omitted chunk and the assurance level actually checked."""

    chunk_id: str
    source_path: str
    section_heading: str | None
    token_count: int
    omission_reason: str
    text: str | None          # None unless status is recovered/recovered_unverified
    fingerprint: str          # the chunk fingerprint recorded by the receipt
    verified: bool            # text is provably the exact omitted content
    status: str               # one of RECOVERY_STATUSES
    note: str | None = None
    verification_level: str = "none"
    byte_start: int = 0
    byte_end: int = 0
    fragment_sha256: str = ""
    source_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ── recovery bundle (the project-local store of recoverable content) ─────────
def build_recovery_bundle(index: dict[str, Any]) -> dict[str, Any]:
    """Capture full chunk text + integrity hashes from a ContextIndex dict.

    This is the *only* place full omitted text is retained; keep it project-local.
    """
    chunks: dict[str, Any] = {}
    for c in _list_of_mappings(_dict_or_empty(index).get("chunks", [])):
        chunk_id = _str_or_default(c.get("chunk_id"))
        if not chunk_id:
            continue
        text = _str_or_default(c.get("text"))
        chunks[chunk_id] = {
            "text": text,
            "fingerprint": _str_or_default(c.get("fingerprint")),
            "fragment_sha256": (
                _str_or_default(c.get("fragment_sha256")) or byte_digest(text)
            ),
            "source_sha256": _str_or_default(c.get("source_sha256")),
            "byte_start": max(0, _int_or_default(c.get("byte_start"))),
            "byte_end": max(0, _int_or_default(c.get("byte_end"))),
            # Retained for readers that understand only recovery schema v1.
            "content_sha": text_fingerprint(text),
            "source_path": _str_or_default(c.get("source_path")),
            "section_heading": _optional_str(c.get("section_heading")),
            "token_count": max(0, _int_or_default(c.get("token_count"))),
        }
    return {"schema": RECOVERY_SCHEMA, "chunk_count": len(chunks), "chunks": chunks}


def recovery_path(receipt_id: str, store_dir: str | Path | None = None) -> Path:
    if not isinstance(receipt_id, str) or not re.fullmatch(r"cr_[A-Za-z0-9_-]+", receipt_id):
        raise ValueError("invalid receipt identity for recovery")
    base = Path(store_dir) if store_dir is not None else _store.resolve_store()
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    _store._keep_out_of_git(base)
    candidate = base / f"{receipt_id}{RECOVERY_SUFFIX}"
    if candidate.is_symlink() or candidate.resolve().parent != base.resolve():
        raise ValueError("recovery artifact must remain in the declared store")
    return candidate


def save_recovery_bundle(
    receipt_id: str, bundle: dict[str, Any], store_dir: str | Path | None = None
) -> Path:
    return _store.write_json(recovery_path(receipt_id, store_dir), bundle)


def load_recovery_bundle(
    receipt_id: str, store_dir: str | Path | None = None
) -> dict[str, Any] | None:
    path = recovery_path(receipt_id, store_dir)
    if not path.exists():
        return None
    return _store.read_json(path)


# ── recovery ─────────────────────────────────────────────────────────────────
def _resolve_source(
    receipt_id: str,
    index: dict[str, Any] | None,
    bundle: dict[str, Any] | None,
    store_dir: str | Path | None,
) -> dict[str, dict[str, Any]]:
    """Resolve chunk_id -> recovery entry, in priority order: explicit bundle,
    explicit index (converted), then the persisted bundle for this receipt."""
    if bundle is not None:
        return _chunk_entries(_dict_or_empty(bundle).get("chunks", {}))
    if index is not None:
        return _chunk_entries(build_recovery_bundle(index).get("chunks", {}))
    loaded = load_recovery_bundle(receipt_id, store_dir) if receipt_id else None
    return _chunk_entries(_dict_or_empty(loaded).get("chunks", {})) if loaded else {}


# ── omission addressability ──────────────────────────────────────────────────
# ``omitted_context`` is a bounded, score-descending *listing* -- selection.
# MAX_OMITTED_LISTED caps it at 20 entries in both backends -- not a census. The
# recovery bundle retains every chunk, and the receipt's own
# ``source_fingerprints.fragment_bytes`` attests the exact-UTF-8 digest of every
# chunk in the index, listed or not.
#
# Filtering a *requested* chunk_id through that listing therefore turned a
# disclosed listing cap into an undisclosed recovery cap: on a 280-chunk
# recoverable receipt, 246 chunks whose bytes, offsets and digests were all
# present in the 660 KB bundle on disk returned ``[]``, and a fabricated id
# returned ``[]`` too, so "not addressable", "does not exist" and "nothing was
# omitted" were indistinguishable. A requested id is now resolved against the
# bundle, with the digest taken from the receipt's own attestation -- so an
# unlisted chunk is verified exactly as strongly as a listed one, never more
# weakly, and the states are distinguishable.
#
# ``chunk_id=None`` still returns exactly the receipt's listing. That is the
# receipt's disclosed scope, and every id in it is individually addressable, so
# the cap is no longer load-bearing for recovery. The *full* unselected census
# is owned by ``context_commit.recover_committed_chunks``, which verifies the
# whole commit against an independently issued anchor before materializing it;
# ``context_commit.verify_context_commit`` also reconciles its
# ``omitted_context_recovery`` check against ``len(omitted_context)``.
def _attested_digests(rec: dict[str, Any]) -> tuple[
    dict[str, str], dict[str, str], dict[str, str]
]:
    """Receipt-owned digests for every chunk: fragment bytes, chunk fp, source."""
    fingerprints = _dict_or_empty(rec.get("source_fingerprints", {}))

    def _digest_map(key: str) -> dict[str, str]:
        return {
            str(k): _str_or_default(v)
            for k, v in _dict_or_empty(fingerprints.get(key)).items()
        }

    return (
        _digest_map("fragment_bytes"),
        _digest_map("chunks"),
        _digest_map("source_bytes"),
    )


def _terminal(
    chunk_id: str,
    *,
    status: str,
    note: str,
    entry: dict[str, Any] | None = None,
    fingerprint: str = "",
) -> RecoveredChunk:
    """A result that carries a reason instead of text, never an empty list."""
    known = entry or {}
    return RecoveredChunk(
        chunk_id=chunk_id,
        source_path=_str_or_default(known.get("source_path")),
        section_heading=_optional_str(known.get("section_heading")),
        token_count=max(0, _int_or_default(known.get("token_count"))),
        omission_reason="",
        text=None,
        fingerprint=fingerprint,
        verified=False,
        status=status,
        note=note,
        byte_start=max(0, _int_or_default(known.get("byte_start"))),
        byte_end=max(0, _int_or_default(known.get("byte_end"))),
        fragment_sha256=_str_or_default(known.get("fragment_sha256")),
        source_sha256=_str_or_default(known.get("source_sha256")),
    )


def _resolve_unlisted(
    chunk_id: str, rec: dict[str, Any], source: dict[str, dict[str, Any]]
) -> dict[str, Any] | RecoveredChunk:
    """Resolve an id absent from ``omitted_context`` against the bundle.

    Returns a receipt-attested descriptor the shared verification path can
    check, or a terminal result naming why the id is not recoverable.
    """
    # The bundle retains selected chunks too, so this check has to come first:
    # a selected id is not an omission, and reporting its bytes as a recovered
    # omission would be the same category confusion in the other direction.
    selected = {
        _str_or_default(item.get("chunk_id"))
        for item in _list_of_mappings(rec.get("selected_context", []))
    }
    if chunk_id in selected:
        return _terminal(
            chunk_id,
            status=STATUS_NOT_OMITTED,
            note="This chunk was selected, not omitted; its full text is "
                 "already in the receipt's selected_context.",
        )
    if not source:
        return _terminal(
            chunk_id,
            status=STATUS_UNAVAILABLE,
            note="No recovery data for this chunk. Create the receipt via "
                 "run_recoverable_pipeline(), or pass index=/bundle=.",
        )
    entry = source.get(chunk_id)
    if entry is None:
        return _terminal(
            chunk_id,
            status=STATUS_NOT_FOUND,
            note="No chunk with this id exists in the recovery bundle for this "
                 "receipt, so there is nothing to recover.",
        )

    attested_fragment, attested_chunk, attested_source = _attested_digests(rec)
    source_path = _str_or_default(entry.get("source_path"))
    if chunk_id not in attested_fragment:
        return _terminal(
            chunk_id,
            status=STATUS_NOT_ADDRESSABLE,
            note="The bundle holds this chunk, but the receipt carries no "
                 "exact-byte attestation for it, so recovery cannot prove the "
                 "bytes are the ones this receipt omitted. Re-create the "
                 "receipt so source_fingerprints.fragment_bytes covers it, or "
                 "recover against an anchored context commit.",
            entry=entry,
            fingerprint=attested_chunk.get(
                chunk_id, _str_or_default(entry.get("fingerprint"))
            ),
        )
    # Offsets are the bundle's -- the receipt attests digests per chunk, not
    # offsets, for anything outside its listing -- so the shared range check is
    # a no-op here. The digest checks that decide `verified` are receipt-owned.
    return {
        "chunk_id": chunk_id,
        "source_path": source_path,
        "section_heading": _optional_str(entry.get("section_heading")),
        "token_count": max(0, _int_or_default(entry.get("token_count"))),
        "omission_reason": "not_selected",
        "fingerprint": attested_chunk.get(
            chunk_id, _str_or_default(entry.get("fingerprint"))
        ),
        "byte_start": max(0, _int_or_default(entry.get("byte_start"))),
        "byte_end": max(0, _int_or_default(entry.get("byte_end"))),
        "fragment_sha256": attested_fragment[chunk_id],
        "source_sha256": attested_source.get(
            source_path, _str_or_default(entry.get("source_sha256"))
        ),
    }


def recover_omitted(
    receipt: dict[str, Any] | ContextReceipt,
    chunk_id: str | None = None,
    *,
    index: dict[str, Any] | None = None,
    bundle: dict[str, Any] | None = None,
    store_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Recover the full, digest-verified text of omitted chunk(s).

    Pass ``chunk_id`` to recover one chunk, or omit it to recover the receipt's
    listed omissions. Full text is sourced (in priority order) from an explicit
    ``bundle``, an explicit ``index`` (a ContextIndex dict), or the persisted
    recovery bundle for this receipt.

    A requested ``chunk_id`` is resolved against the bundle, not against the
    20-entry ``omitted_context`` listing, so every chunk the bundle retains is
    addressable. ``verified`` is True only when the recovered bytes match a
    digest the receipt itself recorded. A single-id request always returns one
    result whose ``status`` says what happened -- ``recovered``,
    ``recovered_unverified``, ``not_addressable`` (in the bundle, unattested by
    this receipt), ``not_omitted`` (selected), ``not_found`` (no such chunk) or
    ``unavailable`` (no bundle resolved) -- never a bare empty list.
    """
    rec = receipt if isinstance(receipt, dict) else receipt.to_dict()
    receipt_id = _str_or_default(rec.get("receipt_id", ""))
    listed = _list_of_mappings(rec.get("omitted_context", []))

    # Nothing omitted and no specific chunk requested: there is nothing to
    # recover, so never reach for a store. Resolving unconditionally made a
    # receipt that omitted nothing fail on its own identity instead of
    # returning an empty list. The identity check in `recovery_path` is a
    # path-safety control and stays strict for real recovery attempts.
    if chunk_id is None and not listed:
        return []

    source = _resolve_source(receipt_id, index, bundle, store_dir)

    if chunk_id is None:
        omitted = listed
    else:
        requested_id = _str_or_default(chunk_id)
        omitted = [
            item
            for item in listed
            if _str_or_default(item.get("chunk_id")) == requested_id
        ]
        if not omitted:
            resolved = _resolve_unlisted(requested_id, rec, source)
            if isinstance(resolved, RecoveredChunk):
                return [resolved.to_dict()]
            omitted = [resolved]

    if not omitted:
        return []

    results: list[RecoveredChunk] = []
    for item in omitted:
        cid = _str_or_default(item.get("chunk_id"))
        recorded_fp = _str_or_default(item.get("fingerprint"))
        recorded_fragment_sha = _str_or_default(item.get("fragment_sha256"))
        recorded_source_sha = _str_or_default(item.get("source_sha256"))
        recorded_start = max(0, _int_or_default(item.get("byte_start")))
        recorded_end = max(0, _int_or_default(item.get("byte_end")))
        common = dict(
            chunk_id=cid,
            source_path=_str_or_default(item.get("source_path")),
            section_heading=_optional_str(item.get("section_heading")),
            token_count=max(0, _int_or_default(item.get("token_count"))),
            omission_reason=_str_or_default(item.get("omission_reason")),
            fingerprint=recorded_fp,
            byte_start=recorded_start,
            byte_end=recorded_end,
            fragment_sha256=recorded_fragment_sha,
            source_sha256=recorded_source_sha,
        )
        entry = source.get(cid)
        if entry is None:
            results.append(RecoveredChunk(
                **common, text=None, verified=False, status=STATUS_UNAVAILABLE,
                note="No recovery data for this chunk. Create the receipt via "
                     "run_recoverable_pipeline(), or pass index=/bundle=.",
            ))
            continue

        text = _str_or_default(entry.get("text"))
        actual_fragment_sha = byte_digest(text)
        if recorded_fragment_sha:
            entry_fragment_sha = _str_or_default(entry.get("fragment_sha256"))
            entry_source_sha = _str_or_default(entry.get("source_sha256"))
            range_matches = (
                recorded_start == max(0, _int_or_default(entry.get("byte_start")))
                and recorded_end == max(0, _int_or_default(entry.get("byte_end")))
            )
            source_matches = (
                not recorded_source_sha
                or not entry_source_sha
                or recorded_source_sha == entry_source_sha
            )
            bundle_matches = (
                not entry_fragment_sha or actual_fragment_sha == entry_fragment_sha
            )
            receipt_matches = actual_fragment_sha == recorded_fragment_sha
            verified = bool(
                receipt_matches and bundle_matches and range_matches and source_matches
            )
            verification_level = "exact_utf8_bytes" if verified else "none"
            if not receipt_matches:
                note = "Recovered text failed the receipt's exact-byte digest."
            elif not bundle_matches:
                note = "Recovered text failed the recovery bundle's exact-byte digest."
            elif not range_matches:
                note = "Recovery bundle byte range does not match the receipt."
            elif not source_matches:
                note = "Recovery bundle source digest does not match the receipt."
            else:
                note = None
        else:
            # Backward compatibility for v1 receipts. This validates normalized
            # text, not exact bytes, so callers can distinguish the weaker proof.
            chunk_matches = (
                not recorded_fp
            ) or _str_or_default(entry.get("fingerprint")) == recorded_fp
            text_intact = text_fingerprint(text) == _str_or_default(
                entry.get("content_sha")
            )
            verified = bool(chunk_matches and text_intact)
            verification_level = "legacy_normalized_text" if verified else "none"
            note = (
                None
                if verified
                else (
                    "Chunk fingerprint does not match the receipt."
                    if not chunk_matches
                    else "Stored text failed its legacy normalized-text hash."
                )
            )
        results.append(RecoveredChunk(
            **common, text=text, verified=verified,
            status=STATUS_RECOVERED if verified else STATUS_UNVERIFIED,
            note=note,
            verification_level=verification_level,
        ))
    return [r.to_dict() for r in results]
