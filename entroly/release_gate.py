"""Content-free, session-scoped approval of a fixed candidate across reviewers.

This module receives opaque random references and boolean observations from a
trusted host. The host authenticates identities, maps references to immutable
objects, runs the independent probes and owns the final atomic commit. No path,
URL, payload, user prompt, SQL, credential or digest is part of this protocol.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from threading import Lock
from uuid import UUID, uuid4


class Surface(Enum):
    WEB = "web"
    MOBILE = "mobile"
    API = "api"
    DATABASE = "database"
    CONTRACT = "contract"


Check = tuple[int, Surface]


def _id(value):
    return type(value) is UUID and value.version == 4


@dataclass(frozen=True, slots=True, repr=False)
class Approval:
    """One immutable, host-approved release. Rule numbers are task-local."""

    task: UUID
    revision: int
    contract: UUID
    candidate: UUID
    environment: UUID
    reviewers: tuple[UUID, ...]
    requirements: frozenset[int]
    checks: frozenset[Check]

    def __post_init__(self):
        refs = (self.task, self.contract, self.candidate, self.environment)
        if (
            type(self.reviewers) is not tuple
            or not 1 <= len(self.reviewers) <= 16
            or not all(map(_id, refs + self.reviewers))
            or len(set(refs + self.reviewers)) != len(refs) + len(self.reviewers)
        ):
            raise ValueError("invalid or duplicate opaque identities")
        if type(self.revision) is not int or self.revision <= 0:
            raise ValueError("invalid revision")
        if (
            type(self.requirements) is not frozenset
            or not 1 <= len(self.requirements) <= 128
            or any(
                type(r) is not int or not 1 <= r <= 999999 for r in self.requirements
            )
            or type(self.checks) is not frozenset
            or not 1 <= len(self.checks) <= 640
            or any(
                type(c) is not tuple
                or len(c) != 2
                or type(c[0]) is not int
                or type(c[1]) is not Surface
                for c in self.checks
            )
            or {c[0] for c in self.checks} != self.requirements
        ):
            raise ValueError("every approved requirement needs coverage")


@dataclass(frozen=True, slots=True, repr=False)
class Observation:
    challenge: UUID
    approval: Approval
    check: Check
    passed: bool


@dataclass(frozen=True, slots=True)
class Result:
    decision: str
    ticket: UUID | None = field(default=None, repr=False)
    failed: tuple[Check, ...] = ()


class ReleaseGate:
    """A single linear review. No authority to deploy is exposed to MCP callers.

    Each ticket is single-use. Restart with fresh host approval after a change
    or an indeterminate commit. Cross-process idempotency and rollback protection
    must be enforced by the host's release ledger, keyed by the approval.
    """

    def __init__(
        self,
        approval: Approval,
        current: Callable[[], Approval],
        probes: Mapping[Check, Callable[[Approval, UUID], Observation]],
        *,
        contract_batch: Callable[
            [Approval, tuple[tuple[Check, UUID], ...]], tuple[Observation, ...]
        ]
        | None = None,
    ):
        if type(approval) is not Approval or not callable(current):
            raise ValueError("invalid host approval")
        self._batch = contract_batch
        self._group = ()
        if contract_batch is not None:
            self._group = tuple(
                sorted(
                    (c for c in approval.checks if c[1] is Surface.CONTRACT),
                    key=lambda c: c[0],
                )
            )
            if not self._group or not callable(contract_batch):
                raise ValueError("invalid contract batch")
        self._probes = dict(probes)
        if self._probes.keys() != approval.checks.difference(self._group) or any(
            type(k) is not tuple
            or type(k[0]) is not int
            or type(k[1]) is not Surface
            or not callable(fn)
            for k, fn in self._probes.items()
        ):
            raise ValueError("missing or unexpected probe")
        self._approval = approval
        self._current = current
        self._lock = Lock()
        self._index = 0
        self._ticket = uuid4()

    @property
    def initial_ticket(self):
        return self._ticket if self._index == 0 else None

    def _fresh(self):
        record = self._current()
        return type(record) is Approval and record == self._approval

    def _observations(self):
        # Each evaluation has fresh challenges, including the final commit.
        # A single immutable contract can cover multiple rules in one pass.
        if self._batch is not None:
            challenges = tuple((check, uuid4()) for check in self._group)
            answers = self._batch(self._approval, challenges)
            if type(answers) is not tuple or len(answers) != len(challenges):
                raise ValueError("incomplete contract evidence")
            for (check, nonce), answer in zip(challenges, answers, strict=True):
                yield check, nonce, answer
        for check in sorted(self._probes, key=lambda c: (c[0], c[1].value)):
            nonce = uuid4()
            yield check, nonce, self._probes[check](self._approval, nonce)

    def _evaluate(self):
        failed = []
        for check, nonce, answer in self._observations():
            if (
                type(answer) is not Observation
                or not _id(answer.challenge)
                or answer.challenge != nonce
                or type(answer.approval) is not Approval
                or answer.approval != self._approval
                or type(answer.check) is not tuple
                or len(answer.check) != 2
                or type(answer.check[0]) is not int
                or type(answer.check[1]) is not Surface
                or answer.check != check
                or type(answer.passed) is not bool
            ):
                return Result("unverifiable")
            if not answer.passed:
                failed.append(check)
        if not self._fresh():
            return Result("stale")
        return Result("block", failed=tuple(failed)) if failed else None

    def handoff(self, actor: UUID, ticket: UUID) -> Result:
        """The trusted host supplies the authenticated reviewer, never an agent label."""
        with self._lock:
            if not _id(ticket) or ticket != self._ticket:
                return Result("invalid_ticket")
            route = self._approval.reviewers
            if (
                self._index >= len(route)
                or not _id(actor)
                or actor != route[self._index]
            ):
                return Result("wrong_reviewer")
            self._ticket = None
            try:
                if not self._fresh():
                    return Result("stale")
                if self._index == len(route) - 1:
                    failure = self._evaluate()
                    if failure:
                        return failure
                self._index += 1
                self._ticket = uuid4()
                return Result(
                    "reviewed" if self._index == len(route) else "pending", self._ticket
                )
            except Exception:
                return Result("unverifiable")

    def commit(
        self, ticket: UUID, commit_if_current: Callable[[Approval], bool]
    ) -> Result:
        """Recheck independently and consume before attempting the host transaction."""
        with self._lock:
            if (
                not _id(ticket)
                or ticket != self._ticket
                or self._index != len(self._approval.reviewers)
            ):
                return Result("invalid_ticket")
            self._ticket = None
            try:
                if not self._fresh():
                    return Result("stale")
                failure = self._evaluate()
                if failure:
                    return failure
            except Exception:
                return Result("unverifiable")
            try:
                done = commit_if_current(self._approval)
            except Exception:
                return Result("commit_unknown")
            if done is False:
                return Result("commit_refused")
            return Result("committed" if done is True else "commit_unknown")
