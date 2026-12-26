"""Session-only host acceptance of handoffs. No solver, network client or persistence."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
import secrets
from typing import Any

from .context_receipts.models import stable_hash


def _outcome(
    reply: Any, challenge: str, digest: str, checks: tuple[str, ...]
) -> tuple[str, ...]:
    if (
        type(reply) is not dict
        or set(reply) != {"challenge", "candidate_sha256", "checks"}
        or reply["challenge"] != challenge
        or reply["candidate_sha256"] != digest
    ):
        raise ValueError("verifier response does not match this attempt")
    outcomes = reply["checks"]
    if (
        type(outcomes) is not dict
        or set(outcomes) != set(checks)
        or any(type(v) is not bool for v in outcomes.values())
    ):
        raise ValueError("verifier must report every check exactly once")
    return tuple(k for k in checks if not outcomes[k])


@dataclass(frozen=True)
class HandoffDecision:
    accepted: bool
    reason: str
    artifact_sha256: str
    contract_sha256: str
    failed_checks: tuple[str, ...] = ()


class HandoffAcceptanceGate:
    """A trusted host supplies the oracle and freezes the checks before delegation.

    Callbacks are trusted executable host code. The host owns isolation and
    resource limits. A coordinator's claimed result never supplies check credit.
    The outcome describes only these files, checks, oracle version and capabilities.
    """

    def __init__(
        self,
        *,
        checks,
        verifier: Callable,
        verifier_id: str,
        required_capabilities=(),
        current: Callable[[], bool] | None = None,
    ):
        if (
            not isinstance(checks, (tuple, list))
            or not 1 <= len(checks) <= 128
            or any(type(c) is not str or not c.strip() or len(c) > 512 for c in checks)
            or len(set(checks)) != len(checks)
            or not callable(verifier)
            or (current is not None and not callable(current))
            or type(verifier_id) is not str
            or not verifier_id.strip()
        ):
            raise ValueError("invalid host acceptance contract")
        caps = tuple(required_capabilities)
        if len(caps) > 16 or any(type(c) is not str or not c for c in caps):
            raise ValueError("invalid capabilities")
        self.checks = tuple(checks)
        self.required_capabilities = frozenset(caps)
        self.verifier = verifier
        self._current = current
        self.contract_sha256 = stable_hash([self.checks, verifier_id, sorted(caps)])

    def verify(
        self,
        files: Mapping[str, str],
        *,
        capabilities=(),
        challenge: str | None = None,
    ) -> HandoffDecision:
        digest = ""

        def decision(ok, reason, failed=()):
            return HandoffDecision(
                ok, reason, digest, self.contract_sha256, tuple(failed)
            )

        try:
            if (
                not isinstance(files, Mapping)
                or not 1 <= len(files) <= 256
                or any(
                    type(p) is not str or type(v) is not str or len(v) > 512 * 1024
                    for p, v in files.items()
                )
                or sum(len(v.encode()) for v in files.values()) > 8 * 1024 * 1024
            ):
                return decision(False, "invalid_artifact")
            frozen = dict(files)
            digest = stable_hash(frozen)
            if not self.required_capabilities <= set(capabilities):
                return decision(False, "successor_capability_mismatch")
            nonce = (
                challenge
                if (type(challenge) is str and len(challenge) >= 32)
                else secrets.token_hex(32)
            )
            request = dict(
                files=deepcopy(frozen),
                checks=list(self.checks),
                candidate_sha256=digest,
                challenge=nonce,
            )
            reply = self.verifier(request)
            if request.get("files") != frozen or request.get("checks") != list(
                self.checks
            ):
                return decision(False, "verifier_mutated_inputs")
            failures = _outcome(reply, nonce, digest, self.checks)
            if dict(files) != frozen:
                return decision(False, "artifact_changed_during_check")
            return decision(
                not failures,
                "verified" if not failures else "acceptance_check_failed",
                failures,
            )
        except Exception:
            return decision(False, "unverifiable_host_evidence")

    def is_current(self, decision: HandoffDecision, files: Mapping[str, str]) -> bool:
        """Check bindings only. A live API still requires a fresh verify call."""
        try:
            return bool(
                decision.accepted
                and decision.contract_sha256 == self.contract_sha256
                and decision.artifact_sha256 == stable_hash(dict(files))
                and (self._current is None or self._current() is True)
            )
        except Exception:
            return False
