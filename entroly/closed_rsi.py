"""Opt-in MCP research preview. All ranking and promotion is shadow-only.

Only the original MCP order is delivered. A scoped read followed by a reported
test pass supplies a first-read label, not proof that a repair was correct.
No disk, model, network, shell, callback or source modification capability.
"""

from __future__ import annotations

import hashlib
import re
import secrets
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass

from . import closed_rsi_verifier

RATES = (0.0625, 0.25, 0.75)
SCREEN, SUPPORT, EXAM = 8, 4, 8
CYCLE = SCREEN + 2 * (SUPPORT + EXAM)
MAX_FILES, MAX_PENDING, MAX_PROBES = 10, 32, 64
TTL = 900
Votes = tuple[int, int, int, int]
Row = tuple[Votes, int]


@dataclass(frozen=True)
class Policy:
    weights: tuple[float, ...] = (0.94, 0.02, 0.02, 0.02)
    rate: float = RATES[0]


def _hit(weights, row):
    votes, label = row
    scores: dict[int, float] = {}
    for vote, weight in zip(votes, weights, strict=True):
        scores[vote] = scores.get(vote, 0) + weight
    return int(max(scores, key=lambda index: (scores[index], -index)) == label)


def _fit(weights, rate, rows):
    hits = 0
    for votes, label in rows:
        hits += _hit(weights, (votes, label))
        n = votes.count(label)
        if n:
            weights = tuple(
                (1 - rate) * w + rate * (0.02 + 0.92 * (v == label) / n)
                for w, v in zip(weights, votes, strict=True)
            )
    return hits, weights


class Shadow:
    """Bounded learner. Compete update rules starting from the same weights."""

    def __init__(self):
        self.policy = Policy()
        self.parent: Policy | None = None
        self.quarantine: set[float] = set()
        self.rows: list[Row] = []
        self.anchors: set[Row] = set()
        self.promotions = self.rollbacks = self.cycles = 0
        self.fixed_hits = self.shadow_hits = self.examples = 0
        self.decision = "collecting"

    def observe(self, row: Row):
        # Score before fitting. A later lost fixed/parent hit revokes the
        # descendant and its learning rate, even between evaluation windows.
        hit = _hit(self.policy.weights, row)
        fixed = int(row[1] == 0)
        self.examples += 1
        self.fixed_hits += fixed
        self.shadow_hits += hit
        if self.parent and not hit and (fixed or _hit(self.parent.weights, row)):
            self.quarantine.add(self.policy.rate)
            self.policy = self.parent
            # Bound lineage storage. A parent that also misses a fixed hit
            # cannot be used as the fallback for this observation.
            if fixed and not _hit(self.policy.weights, row):
                self.policy = Policy()
            self.parent = None if self.policy == Policy() else Policy()
            self.rows.clear()
            self.anchors = {r for r in self.anchors if _hit(self.policy.weights, r)}
            self.rollbacks += 1
            self.decision = "rolled_back"
            return
        self.rows.append(row)
        if len(self.rows) == CYCLE:
            rows, self.rows = tuple(self.rows), []
            self.cycles += 1
            self.decision = "rejected"
            self._challenge(rows)

    def _challenge(self, rows):
        old = self.policy
        rates = [r for r in RATES if r != old.rate and r not in self.quarantine]
        if not rates:
            return
        # Only the screen chooses the new learning rule. Exams are never
        # incorporated in either fit or used to try a second rate.
        rate = max(rates, key=lambda r: _fit(old.weights, r, rows[:SCREEN])[0])
        probes = []
        wins = 0
        for i in (SCREEN, SCREEN + SUPPORT + EXAM):
            support = rows[i : i + SUPPORT]
            exam = rows[i + SUPPORT : i + SUPPORT + EXAM]
            _, parent = _fit(old.weights, old.rate, support)
            _, child = _fit(old.weights, rate, support)
            for row in exam:
                before = _hit(parent, row)
                after = _hit(child, row)
                if not after and (before or row[1] == 0 or _hit(old.weights, row)):
                    return
                wins += after - before
                probes.append(row)
        if wins < 6 or not closed_rsi_verifier.verify(
            old.weights, old.rate, rate, rows, child, tuple(self.anchors)
        ):
            return
        self.anchors.update(row for row in probes if _hit(child, row))
        self.parent = old
        self.policy = Policy(child, rate)
        self.promotions += 1
        self.decision = "shadow_promoted"


def _terms(text):
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def _path(value):
    # Only match relative paths that the server has already authorized.
    path = value.replace("\\", "/")
    if (
        not path
        or len(path) > 512
        or ":" in path
        or any(piece in ("", ".", "..") for piece in path.split("/"))
    ):
        return ""
    return path


@dataclass
class Pending:
    expires: float
    query: bytes
    files: tuple[bytes, ...]
    votes: Votes
    label: int | None = None


class Preview:
    """One per local server. Ephemeral keyed tags, no raw task or file history."""

    def __init__(self):
        self._key = secrets.token_bytes(32)
        self._pending: OrderedDict[bytes, Pending] = OrderedDict()
        self._seen: deque[bytes] = deque(maxlen=128)
        self._lock = threading.Lock()
        self._model = Shadow()
        self._skipped = 0

    def _tag(self, kind, text):
        return hashlib.blake2b(
            (kind + text).encode(), key=self._key, digest_size=16
        ).digest()

    def _expire(self):
        now = time.monotonic()
        while self._pending and next(iter(self._pending.values())).expires <= now:
            self._pending.popitem(last=False)
            self._skipped += 1

    def prepare(self, request_id, query, selected):
        if not query or len(query) > 8192 or not request_id:
            return
        words = _terms(query)
        if not words:
            return
        scores = {}
        for item in selected[:64]:
            if not isinstance(item, dict):
                continue
            source = item.get("source")
            if not isinstance(source, str) or not source.startswith("file:"):
                continue
            path = _path(source[5:].split("#", 1)[0])
            if not path or path in scores:
                continue
            text = item.get("content") or ""
            if not isinstance(text, str):
                continue
            text = text[:8192]
            symbols = " ".join(
                re.findall(r"\b(?:def|class|function|fn|struct)\s+(\w+)", text)
            )
            scores[path] = tuple(len(words & _terms(s)) for s in (path, symbols, text))
            if len(scores) == MAX_FILES:
                break
        if len(scores) < 2:
            return
        values = list(scores.values())

        def best(i):
            return max(range(len(values)), key=lambda j: values[j][i])

        votes = (0, best(0), best(1), best(2))
        tag = self._tag("query", " ".join(query.lower().split()))
        paths = tuple(self._tag("file", path) for path in scores)
        with self._lock:
            self._expire()
            key = self._tag("request", request_id)
            if key in self._pending:
                return
            if len(self._pending) >= MAX_PENDING:
                self._pending.popitem(last=False)
                self._skipped += 1
            self._pending[key] = Pending(time.monotonic() + TTL, tag, paths, votes)

    def read(self, scope, relative_path):
        if not scope or len(scope) > 128:
            return
        with self._lock:
            self._expire()
            pending = self._pending.get(self._tag("request", scope))
            if pending is not None and pending.label is None:
                path = self._tag("file", _path(relative_path))
                # A first read outside the slate is a miss, never cherry-pick a later read.
                pending.label = (
                    pending.files.index(path) if path in pending.files else -1
                )
                pending.files = ()

    def settle(self, request_id, passed):
        if not request_id or len(request_id) > 128:
            return
        with self._lock:
            self._expire()
            pending = self._pending.pop(self._tag("request", request_id), None)
            if pending is None:
                return
            if (
                passed is not True
                or pending.label is None
                or pending.label < 0
                or pending.query in self._seen
            ):
                self._skipped += 1
                return
            self._seen.append(pending.query)
            version = self._model.promotions + self._model.rollbacks
            self._model.observe((pending.votes, pending.label))
            # Never score an in-flight read under a policy chosen later.
            if version != self._model.promotions + self._model.rollbacks:
                self._skipped += len(self._pending)
                self._pending.clear()

    def status(self):
        with self._lock:
            self._expire()
            m = self._model
            return dict(
                mode="research_preview",
                scope="server_memory",
                production_applied=False,
                objective="first_scoped_read_on_reported_test_pass",
                extra_model_calls=0,
                pending=len(self._pending),
                skipped=self._skipped,
                examples=m.examples,
                cycle_size=CYCLE,
                cycle_examples=len(m.rows),
                cycles=m.cycles,
                fixed_hits=m.fixed_hits,
                shadow_hits=m.shadow_hits,
                shadow_promotions=m.promotions,
                rollbacks=m.rollbacks,
                quarantined_rates=len(m.quarantine),
                learning_rate=m.policy.rate,
                last_decision=m.decision,
            )
