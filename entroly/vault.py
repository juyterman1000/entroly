"""Explicit belief data and formatting; historical vault storage is retired."""

from __future__ import annotations

import logging
import math
import os
import re
import random
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from ntpath import splitdrive
from pathlib import Path
from typing import Any

from .path_safety import resolve_file_within, resolve_output_within

logger = logging.getLogger(__name__)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# Vault Configuration
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

VAULT_DIRS = ("beliefs", "verification", "actions", "evolution", "media")


@dataclass
class VaultConfig:
    """Configuration for the Obsidian vault."""
    base_path: str = ""
    auto_create: bool = True
    # Optional host policy. Containment is not proof that file content is safe.
    trusted_source_root: str | None = None

    @property
    def path(self) -> Path:
        if not self.base_path:
            return Path(os.getcwd()) / ".entroly" / "vault"
        return Path(self.base_path)


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# Belief Artifact Schema
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class VaultStorageRemovedError(RuntimeError):
    """Historical vault access is outside the privacy boundary."""


def _atomic_write_text(path: Path, text: str) -> None:
    raise VaultStorageRemovedError("Vault storage has been removed")


def vault_readiness(vault_base: str | Path, project_root: str | Path | None = None) -> dict[str, Any]:
    return {"status": "removed", "belief_count": 0, "has_document_index": False,
            "ready": False, "reasons": ["Vault storage has been removed"]}


def _split_frontmatter(content: str) -> tuple[str, str] | None:
    """Split a belief into its frontmatter block and the rest.

    The closing delimiter is a line that is exactly ``---``. Locating it with
    a substring search instead matched the first ``---`` *anywhere*, so an
    entity of ``x --- y`` ended the block mid-value: the entity parsed as
    ``x`` and every field after it -- status, confidence, sources, the
    claim_id the ledger is keyed by -- spilled into the body. Entity names
    come from indexed source code, so that input is not hypothetical.

    Returns ``(frontmatter_text, body_text)`` or None when there is no
    complete block.
    """

    if not content.startswith("---"):
        return None
    lines = content.splitlines(keepends=True)
    if not lines:
        return None
    consumed = len(lines[0])
    for line in lines[1:]:
        if line.strip() == "---":
            return content[len(lines[0]) : consumed], content[consumed + len(line) :]
        consumed += len(line)
    return None


def _set_frontmatter_field(content: str, key: str, value: Any) -> str:
    """Rewrite one frontmatter key, leaving the body untouched.

    The body is prose compiled from source docstrings, so it can legitimately
    contain the text ``confidence: 0.5`` or ``status: inferred``. An unanchored
    ``str.replace`` over the whole document rewrote those too, silently
    changing what a belief claims about the code while updating its metadata.
    Only the region above the closing ``---`` is eligible, and only the first
    match of an anchored key.
    """

    import re

    if not content.startswith("---"):
        return content
    end = content.find("\n---", 3)
    if end < 0:
        return content

    head, tail = content[:end], content[end:]
    pattern = re.compile(rf"^{re.escape(key)}:[^\r\n]*$", re.MULTILINE)
    if not pattern.search(head):
        return content
    return pattern.sub(f"{key}: {_yaml_scalar(value)}", head, count=1) + tail


def _yaml_scalar(value: Any) -> str:
    """Flatten a value to a single frontmatter line.

    The frontmatter parser is line-based, so any newline in a value begins a
    new key and lets that value forge the ones around it. Collapsing all
    whitespace is enough to close that, and is lossless for the identifiers,
    paths and timestamps these fields actually hold.
    """

    return " ".join(str(value).split())


@dataclass
class BeliefArtifact:
    """A machine-auditable belief written to the vault."""
    claim_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    entity: str = ""
    status: str = "inferred"  # observed | inferred | verified | stale | hypothesis
    confidence: float = 0.5
    sources: list[str] = field(default_factory=list)
    last_checked: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    derived_from: list[str] = field(default_factory=list)
    title: str = ""
    body: str = ""
    # Directory the sources are relative to, itself relative to the project
    # root. `entroly compile scripts` records `helper.py` as a source and
    # `scripts` here, so the pair resolves to exactly one file. Without it a
    # source is only a suffix and can be matched against the wrong file, or
    # against none. Empty on beliefs written before this field existed, and
    # omitted from the frontmatter in that case so their bytes do not change.
    source_root: str = ""
    # Source-policy classification, not factual confidence or content safety.
    # Values: trusted, untrusted, mixed, unknown. A configured host root is
    # checked again on read; absent policy, legacy records remain compatible.
    trust_class: str = "unknown"

    def to_markdown(self) -> str:
        """Render as markdown with YAML frontmatter."""
        # Frontmatter is parsed line by line, so a newline inside any value
        # starts a new key. Entity names come from indexed source code, which
        # is untrusted input: an entity of "x\nclaim_id: FORGED" rewrote the
        # claim_id -- the identifier the append-only ledger is cross-referenced
        # by. Every scalar is flattened to one line before it is written.
        # An unsourced belief must not be rendered as though it cited a source
        # named "unknown". A reader -- human or machine -- cannot tell that
        # apart from a real citation, so a belief carrying `status: verified`
        # and `confidence: 0.99` was stored looking sourced when nothing backed
        # it. Entroly's vault contract requires evidence-bearing writes to carry
        # sources; inventing one is the fail-open direction.
        #
        # An explicit empty list says the same thing truthfully. Frontmatter
        # parsing is unaffected: `_parse_frontmatter` skips list-item lines, so
        # these entries were never read back into the parsed mapping anyway.
        sources_yaml = (
            "\n".join(f"  - {_yaml_scalar(s)}" for s in self.sources)
            if self.sources
            else "  []"
        )
        derived_yaml = (
            "\n".join(f"  - {_yaml_scalar(d)}" for d in self.derived_from)
            if self.derived_from
            else "  - system"
        )
        source_root = _yaml_scalar(self.source_root)
        source_root_yaml = f"source_root: {source_root}\n" if source_root else ""
        trust_yaml = (
            f"trust_class: {_yaml_scalar(self.trust_class)}\n"
            if self.trust_class != "unknown"
            else ""
        )

        return (
            f"---\n"
            f"claim_id: {_yaml_scalar(self.claim_id)}\n"
            f"entity: {_yaml_scalar(self.entity)}\n"
            f"status: {_yaml_scalar(self.status)}\n"
            f"confidence: {self.confidence}\n"
            f"sources:\n{sources_yaml}\n"
            f"{source_root_yaml}"
            f"{trust_yaml}"
            f"last_checked: {_yaml_scalar(self.last_checked)}\n"
            f"derived_from:\n{derived_yaml}\n"
            f"---\n\n"
            f"# {self.title or self.entity}\n\n"
            f"{self.body}\n"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "entity": self.entity,
            "status": self.status,
            "confidence": self.confidence,
            "sources": self.sources,
            "last_checked": self.last_checked,
            "derived_from": self.derived_from,
            "title": self.title,
            "trust_class": self.trust_class,
        }

    @property
    def selection_eligible(self) -> bool:
        """Eligibility under the explicit source policy, before legacy handling."""
        return self.trust_class == "trusted"


@dataclass
class VerificationArtifact:
    """A verification challenge against a belief."""
    challenges: str = ""  # claim_id being challenged
    result: str = "pending"  # confirmed | contradicted | inconclusive | pending
    confidence_delta: float = 0.0
    checked_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    method: str = ""
    title: str = ""
    body: str = ""

    def to_markdown(self) -> str:
        return (
            # Flattened for the same reason as BeliefArtifact: `challenges`
            # holds the claim_id this verification is about, and a newline in
            # any value would let it rewrite the others.
            f"---\n"
            f"challenges: {_yaml_scalar(self.challenges)}\n"
            f"result: {_yaml_scalar(self.result)}\n"
            f"confidence_delta: {self.confidence_delta:+.2f}\n"
            f"checked_at: {_yaml_scalar(self.checked_at)}\n"
            f"method: {_yaml_scalar(self.method)}\n"
            f"---\n\n"
            f"# {self.title}\n\n"
            f"{self.body}\n"
        )




# Trust classification for vault taint propagation

def classify_source_boundary(
    source_path: str, project_root: str | Path | None = None,
) -> str:
    """Classify file provenance under an explicit host-selected root.

    No repository names confer trust. Resolve symlinks and path components;
    missing files cannot establish provenance. ``trusted`` means membership
    in this source policy, not safe instructions or verified content.
    """
    if not source_path or project_root is None:
        return "unknown"
    if "://" in source_path:
        return "untrusted"
    source_path = re.sub(r":\d+(?::\d+)?$", "", source_path)
    try:
        root = Path(project_root).resolve(strict=True)
        raw = Path(source_path)
        resolved = (raw if raw.is_absolute() else root / raw).resolve()
        if not resolved.is_relative_to(root):
            return "untrusted"
        return "trusted" if resolved.is_file() else "unknown"
    except (OSError, ValueError, RuntimeError):
        return "unknown"


def derive_belief_source_class(
    sources: list[str], project_root: str | Path | None = None,
) -> str:
    """Propagate unknown and external provenance instead of discarding it."""
    classes = {classify_source_boundary(source, project_root) for source in sources}
    if not classes or classes == {"unknown"}:
        return "unknown"
    if len(classes) == 1:
        return next(iter(classes))
    return "mixed"


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
# The Vault Manager
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

_WRITABLE_BELIEF_STATUSES = frozenset({
    "hypothesis", "unsupported", "stale", "inferred", "observed", "verified", "ungrounded",
})


def _belief_write_problem(artifact: BeliefArtifact) -> str | None:
    """Why ``artifact`` cannot be written as a belief, or None if it can."""
    if not str(artifact.entity or "").strip():
        return "entity is required"
    try:
        confidence = float(artifact.confidence)
    except (TypeError, ValueError):
        confidence = math.nan
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        return f"confidence must be a number from 0.0 to 1.0, got {artifact.confidence!r}"
    if artifact.status not in _WRITABLE_BELIEF_STATUSES:
        allowed = ", ".join(sorted(_WRITABLE_BELIEF_STATUSES))
        return f"status must be one of {allowed}, got {artifact.status!r}"
    return None


class VaultManager:
    """Retired storage facade. No artifacts are created, loaded or retained."""

    def __init__(self, config: VaultConfig | None = None):
        self.config = config or VaultConfig()
        self._base = self.config.path

    def ensure_structure(self) -> dict[str, Any]:
        return {"status": "removed", "created": []}

    def write_belief(self, artifact: BeliefArtifact) -> dict[str, Any]:
        raise VaultStorageRemovedError("Vault storage has been removed")

    def write_verification(self, artifact: VerificationArtifact) -> dict[str, Any]:
        raise VaultStorageRemovedError("Vault storage has been removed")

    def write_action(self, title: str, content: str, action_type: str = "report") -> dict[str, Any]:
        raise VaultStorageRemovedError("Vault storage has been removed")

    def read_belief(self, entity: str) -> dict[str, Any] | None:
        return None

    def list_beliefs(self) -> list[dict[str, Any]]:
        return []

    def coverage_index(self) -> dict[str, Any]:
        return {"status": "removed", "measurement_available": False,
                "total_beliefs": 0, "verified": 0, "stale": 0, "inferred": 0,
                "average_confidence": 0.0, "entities": []}

    def mark_beliefs_stale_for_files(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {"status": "removed", "updated_entities": [], "updated_files": [], "already_stale": []}

    def backfill_source_roots(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        raise VaultStorageRemovedError("Vault storage has been removed")

    mark_beliefs_ungrounded = backfill_source_roots
    _update_belief_confidence = backfill_source_roots


def _safe_filename(s: str) -> str:
    """Convert a string to a safe filename."""
    import re
    safe = re.sub(r'[^\w\-.]', '_', s.strip().lower())
    safe = re.sub(r'_+', '_', safe).strip('_')
    return safe[:80] or "untitled"


def _entity_of(path: Path) -> str | None:
    return None


def _disambiguated_filename(entity: str) -> str:
    """A filename that survives a sanitisation collision.

    ``_safe_filename`` is many-to-one: it maps every character outside
    ``[\\w.-]`` to ``_`` and truncates at 80, so ``foo::bar`` and ``foo_bar``
    both become ``foo_bar``. Appending a digest of the full entity restores
    injectivity. Used only when a name is already taken by a different entity,
    so every existing belief keeps the filename it was written under.
    """

    import hashlib

    digest = hashlib.sha256(entity.encode("utf-8")).hexdigest()[:10]
    return f"{_safe_filename(entity)[:69]}-{digest}"


def _belief_filenames(entity: str) -> tuple[str, str]:
    """The preferred filename for an entity and its collision-safe alternative."""

    return _safe_filename(entity or "untitled"), _disambiguated_filename(entity)


def _parse_frontmatter(content: str) -> dict[str, Any] | None:
    """Parse YAML frontmatter, including the block sequences beliefs cite.

    Provenance is written as a block sequence -- `sources:` followed by
    indented `- path` lines -- and the previous parser kept only `key: value`
    lines and skipped anything beginning with `-`. So `sources` and
    `derived_from` were written to disk correctly and then dropped on the way
    back in. `read_belief` is returned verbatim by the `vault_query` MCP tool,
    so an agent asking what the vault knows about an entity was told
    `status: verified, confidence: 0.95` with no citations attached and no way
    to check what the claim had been verified against.

    Entroly's vault contract requires beliefs to be machine-auditable and
    omitted evidence to be inspectable. Evidence that survives the write but not the
    read is neither. Every caller that actually needed provenance had worked
    around this by re-scanning the raw text with `_extract_sources` next to its
    parse; fixing the shared parser is what lets those two agree, rather than
    leaving a second extractor free to drift from the first.
    """
    split = _split_frontmatter(content)
    if split is None:
        return None

    result: dict[str, Any] = {}
    pending_key: str | None = None
    for line in split[0].strip().splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        if pending_key is not None:
            if stripped.startswith("- "):
                result.setdefault(pending_key, []).append(stripped[2:].strip())
                continue
            if stripped == "[]":
                # `to_markdown` writes an explicit empty list for a belief that
                # cites nothing. That is a recorded value -- "asked, cited
                # nothing" -- not a missing one, and it must read back as such.
                result[pending_key] = []
                pending_key = None
                continue

        pending_key = None
        if stripped.startswith("-") or ":" not in stripped:
            continue

        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if not key:
            continue
        if value:
            result[key] = value
        else:
            # A bare `key:` opens a block sequence. It only becomes a list if
            # items follow, so a key with a genuinely empty scalar still parses
            # as absent, exactly as it did before.
            pending_key = key
    return result if result else None


_SOURCE_SUFFIXES = frozenset({
    ".py", ".rs", ".js", ".ts", ".tsx", ".jsx", ".go", ".java", ".rb", ".c",
    ".h", ".cpp", ".hpp", ".cs", ".swift", ".kt", ".php", ".scala",
})


_GROUNDEDNESS_SKIP_DIRS = frozenset({
    ".git", ".venv", "venv", "node_modules", "target", "__pycache__",
    ".entroly", ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build",
    ".tmp", "site-packages",
})


def _source_path(citation: str) -> str:
    """Remove the line reference without splitting a Windows drive or UNC path."""
    drive, path = splitdrive(citation.strip().replace("\\", "/"))
    return drive + path.split(":", 1)[0].strip()


def _is_path_like(value: str) -> bool:
    """Whether a recorded source names a file rather than a bare label.

    Beliefs cite `src/mod.py:12`, but also carry sentinels: `write_belief`
    stores `unknown` when no provenance was given. A token with no directory
    separator and no extension is a label, and treating one as a missing file
    would retract a belief for never having recorded where it came from.
    """

    if not value:
        return False
    return "/" in value or bool(Path(value).suffix)


def _path_owner_index(roots: list[Path]) -> dict[str, set[str]]:
    """Map each path suffix to the root-relative directories that can supply it.

    A suffix owned by exactly one directory identifies a belief's
    `source_root`; one owned by several is ambiguous and must stay that way.
    """

    owners: dict[str, set[str]] = {}
    seen_roots: set[Path] = set()
    for root in roots:
        if root in seen_roots or not root.is_dir():
            continue
        seen_roots.add(root)
        stack = [root]
        while stack:
            directory = stack.pop()
            try:
                entries = list(directory.iterdir())
            except OSError:
                continue
            for entry in entries:
                if entry.name in _GROUNDEDNESS_SKIP_DIRS:
                    continue
                if entry.is_dir():
                    stack.append(entry)
                elif entry.is_file():
                    try:
                        parts = entry.relative_to(root).as_posix().split("/")
                    except ValueError:  # pragma: no cover - defensive
                        continue
                    for start in range(len(parts)):
                        suffix = "/".join(parts[start:])
                        owner = "/".join(parts[:start])
                        owners.setdefault(suffix, set()).add(owner)
    return owners


def _path_suffix_index(roots: list[Path]) -> set[str]:
    """Every trailing path fragment of every real file under ``roots``.

    Indexing suffixes rather than full paths is what makes a belief's source
    resolvable without knowing which directory was compiled: `x.py`,
    `pkg/x.py` and `a/pkg/x.py` all hit the same file. Heavy generated trees
    are pruned -- on this repository they are three orders of magnitude larger
    than the source and contain nothing a belief can cite.
    """

    index: set[str] = set()
    seen_roots: set[Path] = set()
    for root in roots:
        if root in seen_roots or not root.is_dir():
            continue
        seen_roots.add(root)
        stack = [root]
        while stack:
            directory = stack.pop()
            try:
                entries = list(directory.iterdir())
            except OSError:
                continue
            for entry in entries:
                if entry.name in _GROUNDEDNESS_SKIP_DIRS:
                    continue
                if entry.is_dir():
                    stack.append(entry)
                elif entry.is_file():
                    try:
                        parts = entry.relative_to(root).as_posix().split("/")
                    except ValueError:  # pragma: no cover - defensive
                        continue
                    for start in range(len(parts)):
                        index.add("/".join(parts[start:]))
    return index


def _extract_sources(content: str) -> list[str]:
    """The sources a belief cites, or an empty list.

    Kept as a named helper because the groundedness scan reads it on its own
    terms, but it no longer walks the frontmatter itself: two extractors that
    can disagree about what a belief cites is the failure the audit trail
    exists to prevent.
    """
    fm = _parse_frontmatter(content) or {}
    value = fm.get("sources")
    return [str(v) for v in value] if isinstance(value, list) else []


def _extract_body(content: str) -> str:
    """Extract body content after frontmatter."""
    split = _split_frontmatter(content)
    if split is None:
        return content
    return split[1].strip()


