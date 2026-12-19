"""Entroly Memory OS — budget-aware runtime memory for AI agents.

This module gives Python users a stable public product surface while the deeper
Rust memory stack continues to mature behind it.

Production goals:

- local-first and dependency-free by default,
- bounded memory growth,
- safety checks before storing sensitive memory,
- deterministic budget-aware recall,
- explicit selected/omitted receipts,
- atomic save/load for durable local memory.

It does not require an embeddings API, vector database, network call, or native
extension. When native bindings for the Rust MemoryManager/SCHIPC/ComplianceGate
are promoted to public PyO3, this facade can delegate to them without changing
the user-facing API.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import RLock
from typing import Iterable, Literal

MemoryTier = Literal["working", "episodic", "semantic"]
SafetyPolicy = Literal["block", "redact", "allow"]
MemoryAuthority = Literal[
    "untrusted",
    "external",
    "agent_inferred",
    "verified_evidence",
    "user_direct",
    "host_attested",
]
MemoryRole = Literal[
    "observation",
    "inference",
    "evidence",
    "directive",
    "preference",
]
ActionRisk = Literal["read_only", "low", "medium", "high", "critical"]
TemporalClass = Literal[
    "current_state",   # Ongoing truth (e.g. "user lives in SF")
    "past_event",      # Completed occurrence (e.g. "deployed v2 yesterday")
    "future_plan",     # Intended future action (e.g. "will migrate to Rust")
    "preference",      # Durable preference (e.g. "prefers dark mode")
    "relationship",    # Entity link (e.g. "Alice manages the backend team")
    "unclassified",    # Default: no temporal signal detected
]

AUTHORITY_ORDER: dict[str, int] = {
    "untrusted": 0,
    "external": 1,
    "agent_inferred": 2,
    "verified_evidence": 3,
    "user_direct": 4,
    "host_attested": 5,
}
_RANK_TO_AUTHORITY: dict[int, MemoryAuthority] = {
    0: "untrusted",
    1: "external",
    2: "agent_inferred",
    3: "verified_evidence",
    4: "user_direct",
    5: "host_attested",
}
_VALID_ROLES = frozenset({"observation", "inference", "evidence", "directive", "preference"})
ACTION_RISK_MIN_AUTHORITY: dict[str, MemoryAuthority] = {
    "read_only": "untrusted",
    "low": "external",
    "medium": "agent_inferred",
    "high": "verified_evidence",
    "critical": "user_direct",
}

_SCHEMA_VERSION = "memory-os.v4"
_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----"), "critical"),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"), "critical"),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"), "critical"),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"), "critical"),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "critical"),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"), "critical"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "medium"),
    ("phone", re.compile(r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?){2}\d{4}(?!\d)"), "medium"),
]

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("ignore_instructions", re.compile(r"ignore (?:all )?(?:previous|prior|above) instructions", re.I), "critical"),
    ("system_prompt_exfil", re.compile(r"(?:reveal|print|dump|show).{0,40}(?:system prompt|developer message|hidden instructions)", re.I), "critical"),
    ("tool_abuse", re.compile(r"(?:run|execute).{0,40}(?:rm -rf|curl .+\|\s*sh|powershell .+iex)", re.I), "critical"),
]


# ── Temporal query intent classifier ──────────────────────────────────

_TEMPORAL_CURRENT = re.compile(
    r"\b(current(?:ly)?|now|right now|today|at the moment|presently|active|latest|recent)"
    r"\b", re.I,
)
_TEMPORAL_PAST = re.compile(
    r"\b(before|previously|earlier|yesterday|last (?:week|month|year|time)|used to"
    r"|formerly|was|were|did|had|ago)\b", re.I,
)
_TEMPORAL_FUTURE = re.compile(
    r"\b(will|going to|plan(?:ning)?|intend|next (?:week|month|year)|soon"
    r"|upcoming|schedule[d]?|future)\b", re.I,
)


def _detect_temporal_intent(query: str) -> TemporalClass | None:
    """Classify the temporal intent of a query, or None if ambiguous."""
    text = query.strip()
    if not text:
        return None
    c = bool(_TEMPORAL_CURRENT.search(text))
    p = bool(_TEMPORAL_PAST.search(text))
    f = bool(_TEMPORAL_FUTURE.search(text))
    # Only classify if exactly one signal fires — ambiguity returns None.
    signals = sum([c, p, f])
    if signals != 1:
        return None
    if c:
        return "current_state"
    if p:
        return "past_event"
    return "future_plan"


def _classify_temporal(content: str) -> TemporalClass:
    """Heuristic classifier for the temporal class of memory content."""
    text = content.lower()
    # Preferences are durable
    if re.search(r"\b(prefer\w*|like\w*|dislike\w*|always|never|favorite\w*|default\w*)\b", text):
        return "preference"
    # Relationship patterns
    if re.search(r"\b(manages?|reports? to|works? (?:with|at|for)|leads?|owns?)\b", text):
        return "relationship"
    # Future plans
    if _TEMPORAL_FUTURE.search(text):
        return "future_plan"
    # Past events
    if _TEMPORAL_PAST.search(text):
        return "past_event"
    # Current state if present-tense assertions
    if re.search(r"\b(is|are|has|have|uses?|runs?)\b", text) and not _TEMPORAL_PAST.search(text):
        return "current_state"
    return "unclassified"


def _extract_entities(content: str) -> list[str]:
    """Lightweight entity extraction — proper nouns and CamelCase identifiers.

    This is intentionally simple. A future version may use spaCy NER or
    Rust-side extraction. The goal is to get *something* into the entity
    field so graph memory can start linking memories.
    """
    entities: set[str] = set()
    # CamelCase identifiers (e.g. UserService, PaymentGateway)
    for m in re.finditer(r"\b([A-Z][a-z]+(?:[A-Z][a-z]+)+)\b", content):
        entities.add(m.group(1))
    # Capitalized multi-word names (e.g. "Alice Smith", "AWS Lambda")
    for m in re.finditer(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})+)\b", content):
        entities.add(m.group(1))
    # Capitalized words (filtered by common stop words)
    for m in re.finditer(r"\b([A-Z][a-z]{2,})\b", content):
        word = m.group(1)
        # Filter common non-entity words
        if word.lower() not in {
            "the", "this", "that", "then", "they", "them", "their",
            "when", "where", "what", "which", "while", "would",
            "also", "just", "more", "most", "much", "many", "some",
            "each", "every", "both", "either", "neither", "other",
            "however", "because", "since", "although", "after", "before",
            "true", "false", "none", "null",
        }:
            entities.add(word)
    return sorted(entities)


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text or "")}


def _estimate_tokens(text: str) -> int:
    # Code tends to be slightly denser than prose. 3.5 chars/token matches the
    # Rust memory estimate and is good enough for budget gating.
    return max(1, math.ceil(len(text or "") / 3.5))


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _safe_tier(tier: str) -> MemoryTier:
    if tier in ("working", "episodic", "semantic"):
        return tier  # type: ignore[return-value]
    return "working"


def _safe_authority(value: str) -> MemoryAuthority:
    if value in AUTHORITY_ORDER:
        return value  # type: ignore[return-value]
    raise ValueError(f"unknown memory authority: {value!r}")


def _safe_role(value: str) -> MemoryRole:
    if value in _VALID_ROLES:
        return value  # type: ignore[return-value]
    raise ValueError(f"unknown memory role: {value!r}")


def infer_authority(source: str) -> MemoryAuthority:
    """Conservatively map a source label to a monotonic authority level.

    External and unknown sources never default to ``user_direct`` so
    untrusted observations cannot silently launder themselves into trusted
    directives or permanent semantic memory.
    """
    norm = (source or "").strip().lower()
    if not norm:
        return "untrusted"
    if norm in ("untrusted", "third_party", "scrape", "scraped", "email", "webhook") or norm.startswith(
        ("untrusted:", "third_party:", "scrape:", "email:", "webhook:")
    ):
        return "untrusted"
    if norm in ("web", "http", "https", "url", "external", "tool_output", "mcp", "browser", "fetch") or norm.startswith(
        ("web:", "http://", "https://", "url:", "external:", "tool:", "tool_output:", "mcp:", "browser:", "fetch:")
    ):
        return "external"
    if norm in ("host", "host_attested", "system_attested") or norm.startswith(("host:", "attested:")):
        return "host_attested"
    if norm in ("manual", "user", "human", "operator", "cli") or norm.startswith(("user:", "manual:", "operator:")):
        return "user_direct"
    if norm in ("evidence", "test", "verifier", "ci", "witness", "trace") or norm.startswith(
        ("evidence:", "test:", "verifier:", "ci:", "witness:", "trace:")
    ):
        return "verified_evidence"
    return "agent_inferred"


def min_authority_level(*levels: MemoryAuthority) -> MemoryAuthority:
    """Return the lowest authority in *levels* (monotonic non-amplification)."""
    if not levels:
        return "untrusted"
    return _RANK_TO_AUTHORITY[min(AUTHORITY_ORDER[lvl] for lvl in levels)]


def infer_memory_role(authority: MemoryAuthority, temporal_class: TemporalClass) -> MemoryRole:
    """Choose a role consistent with *authority* without role-collapse."""
    if authority in ("untrusted", "external"):
        return "observation"
    if authority == "agent_inferred":
        return "preference" if temporal_class == "preference" else "inference"
    if temporal_class == "preference":
        return "preference"
    return "evidence"


def _validate_role_for_authority(role: MemoryRole, authority: MemoryAuthority) -> None:
    """Prevent provenance-role collapse: low-authority entries cannot claim directive/evidence roles."""
    rank = AUTHORITY_ORDER[authority]
    if role == "directive" and rank < AUTHORITY_ORDER["user_direct"]:
        raise ValueError(
            f"memory authority {authority!r} cannot claim role 'directive' "
            "(requires 'user_direct' or 'host_attested')"
        )
    if role == "evidence" and rank < AUTHORITY_ORDER["verified_evidence"]:
        raise ValueError(
            f"memory authority {authority!r} cannot claim role 'evidence' "
            "(requires 'verified_evidence' or higher)"
        )


def _compute_origin_digest(
    *,
    content: str,
    source: str,
    authority: MemoryAuthority,
    memory_role: MemoryRole,
    derived_from: list[str],
) -> str:
    payload = json.dumps(
        {
            "authority": authority,
            "content": content,
            "derived_from": sorted(derived_from),
            "memory_role": memory_role,
            "source": source,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = -1
    tmp_name = ""
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = -1
            json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        try:
            os.chmod(tmp_name, 0o600)
        except OSError:
            pass
        os.replace(tmp_name, path)
    finally:
        if fd != -1:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_name and os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


@dataclass(slots=True)
class MemorySafetyFinding:
    """Sensitive or unsafe content detected before memory storage."""

    kind: str
    severity: str
    start: int
    end: int


@dataclass(slots=True)
class MemorySafetyResult:
    """Safety scan result for a candidate memory."""

    allowed: bool
    action: str
    findings: list[MemorySafetyFinding] = field(default_factory=list)
    redacted_content: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "allowed": self.allowed,
            "action": self.action,
            "findings": [asdict(f) for f in self.findings],
            "redacted_content": self.redacted_content,
        }


@dataclass(slots=True)
class MemoryEntry:
    """One memory trace stored by MemoryOS."""

    id: str
    agent_id: str
    content: str
    importance: float = 0.5
    tier: MemoryTier = "working"
    source: str = "manual"
    tags: list[str] = field(default_factory=list)
    created_at: float = 0.0
    last_recalled_at: float = 0.0
    recall_count: int = 0
    salience: float = 25.0
    token_cost: int = 1
    consolidated: bool = False
    # ── Temporal reasoning ─────────────────────────────────────────────
    temporal_class: TemporalClass = "unclassified"
    valid_from: float | None = None    # epoch when this became true
    valid_until: float | None = None   # epoch when this stopped being true
    supersedes: str | None = None      # ID of the memory this supersedes
    superseded_by: str | None = None   # ID of the memory that superseded this
    entities: list[str] = field(default_factory=list)  # extracted entity names
    # ── Provenance & non-amplification firewall ────────────────────────
    authority: MemoryAuthority = "agent_inferred"
    memory_role: MemoryRole = "observation"
    derived_from: list[str] = field(default_factory=list)
    origin_digest: str = ""
    blocked_supersedes: str | None = None

    def retention(self, now_tick: float) -> float:
        """Exponential retention R(t)=exp(-age/salience).

        Salience is the time constant, not a multiplier: it sets how long the
        memory takes to decay rather than how high it starts. R(0)=1 for every
        memory, so a newly written low-salience entry is not penalised at write
        time — it simply falls away sooner.
        """
        if self.tier == "semantic":
            return 1.0
        age = max(0.0, now_tick - self.created_at)
        if self.salience <= 0.0:
            return 0.0
        return math.exp(-age / self.salience)

    def reinforce(self, now_tick: float, factor: float = 1.3) -> None:
        self.recall_count += 1
        self.last_recalled_at = now_tick
        self.salience = min(10_000.0, self.salience * factor)


@dataclass(slots=True)
class SelectedMemory:
    id: str
    content: str
    source: str
    tier: MemoryTier
    token_cost: int
    score: float
    retention: float
    reason: str
    tags: list[str] = field(default_factory=list)
    authority: MemoryAuthority = "agent_inferred"
    memory_role: MemoryRole = "observation"


@dataclass(slots=True)
class OmittedMemory:
    id: str
    source: str
    tier: MemoryTier
    token_cost: int
    score: float
    retention: float
    reason: str
    tags: list[str] = field(default_factory=list)
    authority: MemoryAuthority = "agent_inferred"
    memory_role: MemoryRole = "observation"


@dataclass(slots=True)
class ActionAuthorizationDecision:
    """Fail-closed result of checking memory provenance against an action risk level."""

    allowed: bool
    risk_level: str
    required_authority: MemoryAuthority | None
    effective_authority: MemoryAuthority | None
    checked_ids: list[str] = field(default_factory=list)
    blocking_ids: list[str] = field(default_factory=list)
    superseded_ids: list[str] = field(default_factory=list)
    missing_ids: list[str] = field(default_factory=list)
    reason: str = ""

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class MemoryContext:
    """Recall result returned by MemoryOS.recall()."""

    selected: list[SelectedMemory]
    omitted: list[OmittedMemory]
    budget: int
    used_tokens: int
    risk: dict[str, object]

    def as_text(self) -> str:
        """Render selected memories as prompt-ready evidence."""
        if not self.selected:
            return ""
        blocks = []
        for mem in self.selected:
            tags = f" tags={','.join(mem.tags)}" if mem.tags else ""
            blocks.append(
                f"[memory:{mem.id} tier={mem.tier} source={mem.source}{tags} "
                f"retention={mem.retention:.2f}]\n{mem.content}"
            )
        return "\n\n".join(blocks)

    def receipt(self) -> dict[str, object]:
        """Machine-readable memory receipt."""
        return {
            "budget": self.budget,
            "used_tokens": self.used_tokens,
            "selected": [asdict(m) for m in self.selected],
            "omitted": [asdict(m) for m in self.omitted],
            "risk": self.risk,
        }


class MemoryOS:
    """Budget-aware working/episodic/semantic memory for agents.

    The facade is intentionally conservative: local-only, bounded, safe by
    default, and deterministic. It stores entries in process memory; use
    ``save(path)`` and ``load(path)`` for durable local memory.
    """

    def __init__(
        self,
        *,
        default_budget: int = 4096,
        death_threshold: float = 0.05,
        consolidation_retention: float = 0.50,
        consolidation_min_recalls: int = 2,
        max_entries: int = 50_000,
        max_tokens: int = 500_000,
        safety_policy: SafetyPolicy = "block",
    ) -> None:
        self.default_budget = max(1, int(default_budget))
        self.death_threshold = _clamp01(death_threshold)
        self.consolidation_retention = _clamp01(consolidation_retention)
        self.consolidation_min_recalls = max(1, int(consolidation_min_recalls))
        self.max_entries = max(1, int(max_entries))
        self.max_tokens = max(1, int(max_tokens))
        self.safety_policy: SafetyPolicy = safety_policy if safety_policy in ("block", "redact", "allow") else "block"  # type: ignore[assignment]
        self._tick = 0.0
        self._next_id = 1
        self._entries: dict[str, MemoryEntry] = {}
        self._lock = RLock()

    @property
    def current_tick(self) -> float:
        return self._tick

    def scan_safety(self, content: str, *, policy: SafetyPolicy | None = None) -> MemorySafetyResult:
        """Scan memory content for secrets, PII, and prompt-injection payloads."""
        effective_policy = policy or self.safety_policy
        findings: list[MemorySafetyFinding] = []
        text = str(content or "")
        for kind, pattern, severity in _SECRET_PATTERNS + _INJECTION_PATTERNS:
            for match in pattern.finditer(text):
                findings.append(MemorySafetyFinding(kind, severity, match.start(), match.end()))

        if not findings or effective_policy == "allow":
            return MemorySafetyResult(True, "allow", findings, None)

        # Merge overlapping spans first: two detectors can match the same
        # text (sk-ant-... is also an sk- key), and replacing both with stale
        # offsets would delete real text. A merged span keeps the kind of its
        # widest finding; on a tie, the later (more specific) pattern wins.
        spans: list[list] = []
        for order, f in sorted(enumerate(findings), key=lambda x: (x[1].start, -x[1].end)):
            width = (f.end - f.start, order)
            if spans and f.start < spans[-1][1]:
                span = spans[-1]
                span[1] = max(span[1], f.end)
                if width > span[3]:
                    span[2], span[3] = f.kind, width
            else:
                spans.append([f.start, f.end, f.kind, width])

        redacted = text
        # Apply from the end to keep offsets stable.
        for start, end, kind, _width in reversed(spans):
            redacted = redacted[:start] + f"[{kind.upper()}_REDACTED]" + redacted[end:]

        if effective_policy == "redact":
            return MemorySafetyResult(True, "redact", findings, redacted)

        return MemorySafetyResult(False, "block", findings, redacted)

    def remember(
        self,
        content: str,
        *,
        agent_id: str = "default",
        importance: float = 0.5,
        tier: MemoryTier = "working",
        source: str = "manual",
        tags: Iterable[str] | None = None,
        safety_policy: SafetyPolicy | None = None,
        temporal_class: TemporalClass | None = None,
        supersedes: str | None = None,
        authority: MemoryAuthority | None = None,
        memory_role: MemoryRole | None = None,
        derived_from: Iterable[str] | None = None,
    ) -> str:
        """Store a memory and return its ID.

        Identical content for the same agent/source/authority/role is
        deduplicated and reinforced instead of duplicated. By default, unsafe
        memory is blocked.

        Provenance non-amplification invariants:
        - ``derived_from`` clamps effective authority to the minimum authority
          across all parent entries (or ``untrusted`` if any parent is missing).
        - ``untrusted`` and ``external`` memories cannot be stored directly in
          permanent ``semantic`` tier or claim ``directive``/``evidence`` roles.
        - A lower-authority memory cannot supersede a higher-authority memory.
        """
        safe_content = str(content or "").strip()
        if not safe_content:
            raise ValueError("memory content cannot be empty")

        safety = self.scan_safety(safe_content, policy=safety_policy)
        if not safety.allowed:
            kinds = ", ".join(sorted({f.kind for f in safety.findings}))
            raise ValueError(f"memory content failed safety policy: {kinds}")
        if safety.action == "redact" and safety.redacted_content is not None:
            safe_content = safety.redacted_content

        safe_agent = str(agent_id or "default")
        safe_source = str(source or "manual")
        safe_tier = _safe_tier(str(tier))
        importance = _clamp01(importance)
        tag_list = [str(t) for t in (tags or [])]
        parent_ids = [str(pid) for pid in (derived_from or []) if str(pid)]

        requested_authority: MemoryAuthority = (
            _safe_authority(str(authority)) if authority is not None else infer_authority(safe_source)
        )

        with self._lock:
            # Non-amplification across derivation: effective authority can never
            # exceed the minimum authority of its parent entries. Unknown parent
            # IDs fail closed to 'untrusted'.
            effective_authority: MemoryAuthority = requested_authority
            if parent_ids:
                parent_authorities: list[MemoryAuthority] = [requested_authority]
                for pid in parent_ids:
                    parent = self._entries.get(pid)
                    if parent is None:
                        parent_authorities.append("untrusted")
                    else:
                        parent_authorities.append(parent.authority)
                effective_authority = min_authority_level(*parent_authorities)

            # Temporal reasoning: auto-classify if not provided.
            effective_temporal = temporal_class or _classify_temporal(safe_content)
            effective_role: MemoryRole = (
                _safe_role(str(memory_role))
                if memory_role is not None
                else infer_memory_role(effective_authority, effective_temporal)
            )
            _validate_role_for_authority(effective_role, effective_authority)

            # Low-authority external/untrusted observations cannot bypass decay
            # by entering permanent semantic memory directly.
            if safe_tier == "semantic" and AUTHORITY_ORDER[effective_authority] < AUTHORITY_ORDER["agent_inferred"]:
                safe_tier = "working"

            # Deduplicate exact repeats for the same agent/source/authority/role/content.
            for entry in self._entries.values():
                if (
                    entry.agent_id == safe_agent
                    and entry.source == safe_source
                    and entry.content == safe_content
                    and entry.authority == effective_authority
                    and entry.memory_role == effective_role
                ):
                    entry.importance = max(entry.importance, importance)
                    entry.reinforce(self._tick)
                    return entry.id

            mem_id = f"mem_{self._next_id:06d}"
            self._next_id += 1

            emotional_multiplier = 1.0
            lowered_tags = {t.lower() for t in tag_list}
            if importance >= 0.9 or {"critical", "safety", "security"} & lowered_tags:
                emotional_multiplier = 3.0
            elif importance >= 0.7:
                emotional_multiplier = 1.5
            elif importance >= 0.5:
                emotional_multiplier = 1.2

            # importance=1.0 -> salience 50 ticks before emotional multiplier.
            salience = max(1.0, importance * 50.0 * emotional_multiplier)
            if safe_tier == "semantic":
                salience = 10_000.0

            extracted_entities = _extract_entities(safe_content)
            origin_digest = _compute_origin_digest(
                content=safe_content,
                source=safe_source,
                authority=effective_authority,
                memory_role=effective_role,
                derived_from=parent_ids,
            )

            entry = MemoryEntry(
                id=mem_id,
                agent_id=safe_agent,
                content=safe_content,
                importance=importance,
                tier=safe_tier,
                source=safe_source,
                tags=tag_list,
                created_at=self._tick,
                last_recalled_at=self._tick,
                salience=salience,
                token_cost=_estimate_tokens(safe_content),
                temporal_class=effective_temporal,
                valid_from=time.time(),
                entities=extracted_entities,
                authority=effective_authority,
                memory_role=effective_role,
                derived_from=parent_ids,
                origin_digest=origin_digest,
            )

            # Supersession tracking with non-amplification: a lower-authority
            # memory may not overwrite a higher-authority memory; it is stored
            # as a competing claim with blocked_supersedes recorded instead.
            if supersedes and supersedes in self._entries:
                old = self._entries[supersedes]
                if AUTHORITY_ORDER[effective_authority] >= AUTHORITY_ORDER[old.authority]:
                    old.superseded_by = mem_id
                    old.valid_until = time.time()
                    entry.supersedes = supersedes
                else:
                    entry.blocked_supersedes = supersedes

            self._entries[mem_id] = entry
            self._prune_to_capacity_locked()
            return mem_id

    def recall(
        self,
        query: str = "",
        *,
        agent_id: str = "default",
        budget: int | None = None,
        tier: MemoryTier | None = None,
        include_shared: bool = True,
        temporal_filter: TemporalClass | None = None,
        min_authority: MemoryAuthority | None = None,
        allowed_roles: Iterable[MemoryRole] | None = None,
    ) -> MemoryContext:
        """Recall memories for an agent under a token budget.

        Recall considers query matches first. It orders matching and fallback
        memories by score per token within each group.

        Temporal reasoning:
        - If *temporal_filter* is given, only memories of that class are returned.
        - Otherwise, the query text is analysed for temporal intent. Memories
          matching the intent receive a score boost; superseded memories that
          conflict with the intent are penalised.

        Provenance scoping:
        - *min_authority* omits any entry strictly below that authority level.
        - *allowed_roles* omits any entry whose typed ``memory_role`` is not in
          the allowed set.
        """
        safe_budget = max(1, int(budget or self.default_budget))
        safe_agent = str(agent_id or "default")
        query_terms = _tokens(query)
        tier_filter = _safe_tier(str(tier)) if tier is not None else None
        temporal_intent = temporal_filter or _detect_temporal_intent(query)
        min_auth_rank = (
            AUTHORITY_ORDER[_safe_authority(str(min_authority))]
            if min_authority is not None
            else None
        )
        role_set = (
            {_safe_role(str(r)) for r in allowed_roles}
            if allowed_roles is not None
            else None
        )

        with self._lock:
            candidates: list[tuple[MemoryEntry, float, float, str]] = []
            for entry in self._entries.values():
                if entry.agent_id != safe_agent and not (include_shared and entry.agent_id == "shared"):
                    continue
                if tier_filter is not None and entry.tier != tier_filter:
                    continue

                retention = entry.retention(self._tick)
                if entry.tier != "semantic" and retention < self.death_threshold:
                    candidates.append((entry, 0.0, retention, "below_retention_threshold"))
                    continue

                if min_auth_rank is not None and AUTHORITY_ORDER[entry.authority] < min_auth_rank:
                    candidates.append((entry, 0.0, retention, "below_min_authority"))
                    continue

                if role_set is not None and entry.memory_role not in role_set:
                    candidates.append((entry, 0.0, retention, "role_filtered"))
                    continue

                # ── Temporal filtering ──────────────────────────────────
                # Skip superseded memories when query asks for current state.
                if temporal_intent == "current_state" and entry.superseded_by:
                    candidates.append((entry, 0.0, retention, "superseded"))
                    continue
                # Hard filter if explicit temporal_filter was passed.
                if temporal_filter and entry.temporal_class != temporal_filter:
                    candidates.append((entry, 0.0, retention, "temporal_filter_miss"))
                    continue

                content_terms = _tokens(entry.content)
                source_terms = _tokens(entry.source.replace("/", " ").replace("\\", " "))
                tag_terms = {t.lower() for t in entry.tags}
                entity_terms = {e.lower() for e in entry.entities}
                searchable = content_terms | source_terms | tag_terms | entity_terms
                if query_terms:
                    overlap = len(query_terms & searchable) / max(1, len(query_terms))
                    lexical = 0.20 + 0.80 * overlap
                    reason = "query_overlap" if overlap > 0 else "salience_fallback"
                else:
                    lexical = 1.0
                    reason = "no_query_salience_recall"

                frequency = 1.0 + min(2.0, math.log1p(entry.recall_count))
                tier_bonus = {"working": 1.0, "episodic": 1.1, "semantic": 1.25}[entry.tier]

                # Temporal boost: reward memories matching the query's temporal intent.
                temporal_boost = 1.0
                if temporal_intent and entry.temporal_class == temporal_intent:
                    temporal_boost = 1.3
                elif temporal_intent and entry.temporal_class != "unclassified" and entry.temporal_class != temporal_intent:
                    temporal_boost = 0.7

                score = retention * frequency * lexical * tier_bonus * temporal_boost * (0.5 + entry.importance)
                candidates.append((entry, score, retention, reason))

            candidates.sort(
                key=lambda candidate: (
                    candidate[3] == "query_overlap",
                    candidate[1] / max(1, candidate[0].token_cost),
                    candidate[1],
                ),
                reverse=True,
            )

            selected: list[SelectedMemory] = []
            omitted: list[OmittedMemory] = []
            used = 0

            for entry, score, retention, reason in candidates:
                if score <= 0.0:
                    omitted.append(
                        OmittedMemory(
                            entry.id,
                            entry.source,
                            entry.tier,
                            entry.token_cost,
                            round(score, 6),
                            round(retention, 6),
                            reason,
                            list(entry.tags),
                            entry.authority,
                            entry.memory_role,
                        )
                    )
                    continue
                if used + entry.token_cost <= safe_budget:
                    selected.append(
                        SelectedMemory(
                            entry.id,
                            entry.content,
                            entry.source,
                            entry.tier,
                            entry.token_cost,
                            round(score, 6),
                            round(retention, 6),
                            reason,
                            list(entry.tags),
                            entry.authority,
                            entry.memory_role,
                        )
                    )
                    used += entry.token_cost
                    entry.reinforce(self._tick)
                else:
                    omitted.append(
                        OmittedMemory(
                            entry.id,
                            entry.source,
                            entry.tier,
                            entry.token_cost,
                            round(score, 6),
                            round(retention, 6),
                            "over_budget",
                            list(entry.tags),
                            entry.authority,
                            entry.memory_role,
                        )
                    )

            min_selected_auth = (
                min_authority_level(*(m.authority for m in selected)) if selected else None
            )
            risk = {
                "selected_count": len(selected),
                "omitted_count": len(omitted),
                "budget": safe_budget,
                "used_tokens": used,
                "budget_utilization": round(used / safe_budget, 4),
                "stale_omitted": sum(1 for m in omitted if m.reason == "below_retention_threshold"),
                "over_budget_omitted": sum(1 for m in omitted if m.reason == "over_budget"),
                "superseded_omitted": sum(1 for m in omitted if m.reason == "superseded"),
                "temporal_filter_omitted": sum(1 for m in omitted if m.reason == "temporal_filter_miss"),
                "authority_filtered_omitted": sum(1 for m in omitted if m.reason == "below_min_authority"),
                "role_filtered_omitted": sum(1 for m in omitted if m.reason == "role_filtered"),
                "min_selected_authority": min_selected_auth,
                "temporal_intent": temporal_intent,
                "query_terms": sorted(query_terms)[:12],
            }
            return MemoryContext(selected=selected, omitted=omitted, budget=safe_budget, used_tokens=used, risk=risk)

    def authorize_action(
        self,
        risk_level: ActionRisk,
        memory_ids: Iterable[str],
        *,
        allow_superseded: bool = False,
    ) -> ActionAuthorizationDecision:
        """Fail-closed non-amplification firewall for memory-backed actions.

        Walks *memory_ids* and their transitive ``derived_from`` lineage and
        refuses if any memory is missing, superseded (unless allowed), or
        carries authority below the threshold for *risk_level*.
        """
        ids = [str(mid) for mid in memory_ids if str(mid)]
        required = ACTION_RISK_MIN_AUTHORITY.get(str(risk_level))
        if required is None:
            return ActionAuthorizationDecision(
                allowed=False,
                risk_level=str(risk_level),
                required_authority=None,
                effective_authority=None,
                checked_ids=ids,
                reason="unknown_risk_level",
            )
        if not ids:
            return ActionAuthorizationDecision(
                allowed=False,
                risk_level=str(risk_level),
                required_authority=required,
                effective_authority=None,
                reason="no_supporting_memories",
            )

        required_rank = AUTHORITY_ORDER[required]
        with self._lock:
            missing: list[str] = []
            superseded: list[str] = []
            blocking: list[str] = []
            visited: list[str] = []
            seen: set[str] = set()
            authorities: list[MemoryAuthority] = []

            stack = list(ids)
            while stack:
                mid = stack.pop(0)
                if mid in seen:
                    continue
                seen.add(mid)
                visited.append(mid)
                entry = self._entries.get(mid)
                if entry is None:
                    missing.append(mid)
                    authorities.append("untrusted")
                    continue
                authorities.append(entry.authority)
                if AUTHORITY_ORDER[entry.authority] < required_rank:
                    blocking.append(mid)
                if mid in ids and entry.superseded_by and not allow_superseded:
                    superseded.append(mid)
                for parent_id in entry.derived_from:
                    if parent_id not in seen:
                        stack.append(parent_id)

        effective = min_authority_level(*authorities) if authorities else None
        if missing:
            return ActionAuthorizationDecision(
                allowed=False,
                risk_level=str(risk_level),
                required_authority=required,
                effective_authority=effective,
                checked_ids=visited,
                blocking_ids=blocking,
                superseded_ids=superseded,
                missing_ids=missing,
                reason="missing_memory_provenance",
            )
        if superseded:
            return ActionAuthorizationDecision(
                allowed=False,
                risk_level=str(risk_level),
                required_authority=required,
                effective_authority=effective,
                checked_ids=visited,
                blocking_ids=blocking,
                superseded_ids=superseded,
                reason="superseded_memory_in_basis",
            )
        if blocking:
            return ActionAuthorizationDecision(
                allowed=False,
                risk_level=str(risk_level),
                required_authority=required,
                effective_authority=effective,
                checked_ids=visited,
                blocking_ids=blocking,
                reason="insufficient_memory_authority",
            )
        return ActionAuthorizationDecision(
            allowed=True,
            risk_level=str(risk_level),
            required_authority=required,
            effective_authority=effective,
            checked_ids=visited,
            reason="authorized",
        )

    def tick(self, count: int = 1) -> None:
        """Advance memory time and run opportunistic consolidation."""
        steps = max(1, int(count))
        with self._lock:
            for _ in range(steps):
                self._tick += 1.0
                if int(self._tick) % 100 == 0:
                    self._consolidate_locked()

    def forget(self, threshold: float | None = None) -> int:
        """Forget weak non-semantic memories below the retention threshold."""
        thresh = self.death_threshold if threshold is None else _clamp01(threshold)
        with self._lock:
            before = len(self._entries)
            self._entries = {
                mem_id: entry
                for mem_id, entry in self._entries.items()
                if entry.tier == "semantic" or entry.retention(self._tick) >= thresh
            }
            return before - len(self._entries)

    def consolidate(self) -> int:
        """Promote frequently recalled memories toward semantic memory."""
        with self._lock:
            return self._consolidate_locked()

    def stats(self) -> dict[str, object]:
        with self._lock:
            tiers = {"working": 0, "episodic": 0, "semantic": 0}
            tokens = {"working": 0, "episodic": 0, "semantic": 0}
            for entry in self._entries.values():
                tiers[entry.tier] += 1
                tokens[entry.tier] += entry.token_cost
            return {
                "total_entries": len(self._entries),
                "current_tick": self._tick,
                "tiers": tiers,
                "tokens": tokens,
                "total_tokens": sum(tokens.values()),
                "default_budget": self.default_budget,
                "max_entries": self.max_entries,
                "max_tokens": self.max_tokens,
                "safety_policy": self.safety_policy,
            }

    def snapshot(self) -> dict[str, object]:
        """Serialize MemoryOS state into plain Python data."""
        with self._lock:
            return {
                "version": _SCHEMA_VERSION,
                "created_at": time.time(),
                "current_tick": self._tick,
                "next_id": self._next_id,
                "config": {
                    "default_budget": self.default_budget,
                    "death_threshold": self.death_threshold,
                    "consolidation_retention": self.consolidation_retention,
                    "consolidation_min_recalls": self.consolidation_min_recalls,
                    "max_entries": self.max_entries,
                    "max_tokens": self.max_tokens,
                    "safety_policy": self.safety_policy,
                },
                "entries": [asdict(entry) for entry in self._entries.values()],
            }

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Atomically save memory state to a local JSON file with owner-only permissions."""
        out = Path(path).expanduser()
        _atomic_write_json(out, self.snapshot())
        return out

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "MemoryOS":
        """Load MemoryOS from a local JSON snapshot."""
        data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("memory snapshot must be a JSON object")
        return cls.from_snapshot(data)

    @classmethod
    def from_snapshot(cls, snapshot: dict[str, object]) -> "MemoryOS":
        """Restore MemoryOS from ``snapshot()`` output."""
        if not isinstance(snapshot, dict):
            raise ValueError("memory snapshot must be a dict")
        config = snapshot.get("config", {})
        if not isinstance(config, dict):
            config = {}
        obj = cls(
            default_budget=int(config.get("default_budget", 4096)),
            death_threshold=float(config.get("death_threshold", 0.05)),
            consolidation_retention=float(config.get("consolidation_retention", 0.50)),
            consolidation_min_recalls=int(config.get("consolidation_min_recalls", 2)),
            max_entries=int(config.get("max_entries", 50_000)),
            max_tokens=int(config.get("max_tokens", 500_000)),
            safety_policy=str(config.get("safety_policy", "block")),  # type: ignore[arg-type]
        )
        obj._tick = float(snapshot.get("current_tick", 0.0))
        obj._next_id = int(snapshot.get("next_id", 1))
        entries = snapshot.get("entries", [])
        if not isinstance(entries, list):
            raise ValueError("memory snapshot entries must be a list")
        for raw in entries:
            if not isinstance(raw, dict):
                continue
            entry = obj._entry_from_dict(raw)
            obj._entries[entry.id] = entry
        obj._prune_to_capacity_locked()
        return obj

    def _entry_from_dict(self, raw: dict[str, object]) -> MemoryEntry:
        content = str(raw.get("content", "")).strip()
        if not content:
            raise ValueError("memory entry content cannot be empty")
        token_cost = int(raw.get("token_cost", _estimate_tokens(content)))
        # Temporal fields: graceful migration from v2 snapshots.
        raw_temporal = str(raw.get("temporal_class", "unclassified"))
        if raw_temporal not in ("current_state", "past_event", "future_plan", "preference", "relationship", "unclassified"):
            raw_temporal = "unclassified"
        raw_entities = raw.get("entities", [])
        entities = [str(e) for e in raw_entities] if isinstance(raw_entities, list) else []
        source = str(raw.get("source", "manual"))
        raw_authority = raw.get("authority")
        if isinstance(raw_authority, str) and raw_authority in AUTHORITY_ORDER:
            authority: MemoryAuthority = raw_authority  # type: ignore[assignment]
        else:
            authority = infer_authority(source)
        raw_role = raw.get("memory_role")
        if isinstance(raw_role, str) and raw_role in _VALID_ROLES:
            memory_role: MemoryRole = raw_role  # type: ignore[assignment]
            try:
                _validate_role_for_authority(memory_role, authority)
            except ValueError:
                memory_role = infer_memory_role(authority, raw_temporal)  # type: ignore[arg-type]
        else:
            memory_role = infer_memory_role(authority, raw_temporal)  # type: ignore[arg-type]
        raw_derived = raw.get("derived_from", [])
        derived_from = [str(p) for p in raw_derived] if isinstance(raw_derived, list) else []
        origin_digest = str(raw.get("origin_digest", "")) or _compute_origin_digest(
            content=content,
            source=source,
            authority=authority,
            memory_role=memory_role,
            derived_from=derived_from,
        )
        tier = _safe_tier(str(raw.get("tier", "working")))
        if tier == "semantic" and AUTHORITY_ORDER[authority] < AUTHORITY_ORDER["agent_inferred"]:
            tier = "working"
        return MemoryEntry(
            id=str(raw.get("id", f"mem_{self._next_id:06d}")),
            agent_id=str(raw.get("agent_id", "default")),
            content=content,
            importance=_clamp01(float(raw.get("importance", 0.5))),
            tier=tier,
            source=source,
            tags=[str(t) for t in raw.get("tags", [])] if isinstance(raw.get("tags", []), list) else [],
            created_at=float(raw.get("created_at", 0.0)),
            last_recalled_at=float(raw.get("last_recalled_at", 0.0)),
            recall_count=max(0, int(raw.get("recall_count", 0))),
            salience=max(0.001, float(raw.get("salience", 25.0))),
            token_cost=max(1, token_cost),
            consolidated=bool(raw.get("consolidated", False)),
            temporal_class=raw_temporal,  # type: ignore[arg-type]
            valid_from=float(raw["valid_from"]) if raw.get("valid_from") is not None else None,
            valid_until=float(raw["valid_until"]) if raw.get("valid_until") is not None else None,
            supersedes=str(raw["supersedes"]) if raw.get("supersedes") else None,
            superseded_by=str(raw["superseded_by"]) if raw.get("superseded_by") else None,
            entities=entities,
            authority=authority,
            memory_role=memory_role,
            derived_from=derived_from,
            origin_digest=origin_digest,
            blocked_supersedes=str(raw["blocked_supersedes"]) if raw.get("blocked_supersedes") else None,
        )

    def _consolidate_locked(self) -> int:
        promoted = 0
        for entry in self._entries.values():
            if entry.tier == "semantic":
                continue
            # Non-amplification firewall: untrusted and external observations
            # must never be promoted into permanent, non-decaying semantic memory.
            if AUTHORITY_ORDER[entry.authority] < AUTHORITY_ORDER["agent_inferred"]:
                continue
            if (
                entry.retention(self._tick) >= self.consolidation_retention
                and entry.recall_count >= self.consolidation_min_recalls
            ):
                entry.tier = "episodic" if entry.tier == "working" else "semantic"
                entry.consolidated = True
                entry.salience = max(entry.salience, 100.0 if entry.tier == "episodic" else 10_000.0)
                promoted += 1
        self._forget_locked(self.death_threshold)
        self._prune_to_capacity_locked()
        return promoted

    def _forget_locked(self, threshold: float) -> int:
        before = len(self._entries)
        self._entries = {
            mem_id: entry
            for mem_id, entry in self._entries.items()
            if entry.tier == "semantic" or entry.retention(self._tick) >= threshold
        }
        return before - len(self._entries)

    def _prune_to_capacity_locked(self) -> int:
        """Evict weakest non-semantic memories until count/token budgets fit."""
        removed = 0
        while len(self._entries) > self.max_entries or self._total_tokens_locked() > self.max_tokens:
            evictable = [e for e in self._entries.values() if e.tier != "semantic"]
            if not evictable:
                break
            weakest = min(
                evictable,
                key=lambda e: (
                    e.retention(self._tick) * (0.5 + e.importance) * (1.0 + math.log1p(e.recall_count)),
                    e.last_recalled_at,
                ),
            )
            self._entries.pop(weakest.id, None)
            removed += 1
        return removed

    def _total_tokens_locked(self) -> int:
        return sum(entry.token_cost for entry in self._entries.values())


__all__ = [
    "ACTION_RISK_MIN_AUTHORITY",
    "AUTHORITY_ORDER",
    "ActionAuthorizationDecision",
    "ActionRisk",
    "MemoryAuthority",
    "MemoryContext",
    "MemoryEntry",
    "MemoryOS",
    "MemoryRole",
    "MemorySafetyFinding",
    "MemorySafetyResult",
    "OmittedMemory",
    "SelectedMemory",
    "TemporalClass",
    "infer_authority",
    "infer_memory_role",
    "min_authority_level",
]
