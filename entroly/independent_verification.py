"""Host-authorized, session-only verification of approved finite-domain contracts."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import stat
import threading
from typing import Literal

from .context_receipts.models import stable_hash
from .domain_oracles import LoadedDomain
from .requirement_evidence import approved_domain
from .shipping_oracle import cents, http_fee, require
from .verification_order import CheckOrder, FAMILIES
from .rsi_modes import RSIMode, resolve_mode

SCHEMA = "entroly.shipping-verification.v1"
LIMIT = 65536


@dataclass(frozen=True)
class VerificationConfig:
    """Trusted host configuration. Never deserialize these fields from MCP."""

    contract: Path | None
    artifact: Path
    learn: bool = False
    disclose: bool = False
    app_factory: Callable | None = None
    environment: str = "tariff-v1"
    mode: str | None = None
    # Optional trusted reader. Return current approved contract bytes on every
    # boundary. Never accept a URL, token or reader from an MCP argument.
    read_approved: Callable[[], bytes] | None = None
    evidence_source: Path | None = None


def _read(path: Path) -> bytes:
    # Reject redirection and special files. Host must protect the parent
    # directories and keep the approved file out of the agent's write set.
    require(path.resolve(strict=True) == path)
    info = path.stat()
    require(stat.S_ISREG(info.st_mode) and info.st_size <= LIMIT and info.st_nlink == 1)
    with path.open("rb") as stream:
        require(os.path.samestat(info, os.fstat(stream.fileno())))
        content = stream.read(LIMIT + 1)
    require(len(content) <= LIMIT)
    return content


def _digest(data):
    return sha256(data).hexdigest()


class VerificationSession:
    def __init__(self, root: Path, config: VerificationConfig):
        self.root = root.resolve(strict=True)
        # Normalize an explicitly configured sibling contract (../approved.json)
        # lexically. Do not resolve a link and silently trust its destination.
        require((config.contract is None) == (config.read_approved is not None))
        self.contract = None
        if config.contract is not None:
            self.contract = Path(os.path.abspath(self.root / config.contract))
            require(not self.contract.is_relative_to(self.root))
        self.evidence_source = None
        self._source_digest = None
        if config.evidence_source is not None:
            self.evidence_source = Path(
                os.path.abspath(self.root / config.evidence_source)
            )
            require(not self.evidence_source.is_relative_to(self.root))
            require(self.evidence_source != self.contract)
        self.artifact = Path(os.path.abspath(self.root / config.artifact))
        require(self.root.is_dir())
        require(self.artifact.is_relative_to(self.root))
        require(".." not in self.artifact.parts)
        require(type(config.learn) is bool and type(config.disclose) is bool)
        require(config.app_factory is None or callable(config.app_factory))
        require(type(config.environment) is str and bool(config.environment.strip()))
        require(config.app_factory is None or config.environment != "tariff-v1")
        require(config.read_approved is None or callable(config.read_approved))
        self.config = config
        self.mode = resolve_mode(config.mode)
        self.lock = threading.Lock()
        self.baseline = None
        self.revision = 0
        self.rules = ()
        self._rule_values = {}
        self.domain: LoadedDomain | None = None
        self.handoff = None
        self.latest = None
        self.scheduler = CheckOrder(self.mode)
        self.anchors = set()
        self.escapes = 0
        self.exhausted = False

    def learning_status(self):
        with self.lock:
            return self.scheduler.status()

    def _approved(self):
        if self.config.read_approved is None:
            assert self.contract is not None
            return _read(self.contract)
        raw = self.config.read_approved()
        require(type(raw) is bytes and 0 < len(raw) <= LIMIT)
        return raw

    def _sync(self):
        raw = self._approved()
        digest = _digest(raw)
        source = (
            _read(self.evidence_source) if self.evidence_source is not None else None
        )
        domain, _ = approved_domain(raw, source)
        revision, rules = domain.revision, domain.rules
        prev_domain_name = self.domain.name if self.domain is not None else domain.name
        from .shipping_oracle import parse

        document = parse(raw)
        context = {
            k: v
            for k, v in document.items()
            if k not in {"revision", "approved", "rules"}
        }
        prev_rules_by_id = self._rule_values if prev_domain_name == domain.name else {}
        latest_by_id = {r["id"]: stable_hash([context, r]) for r in document["rules"]}
        changes = dict(
            added=sorted(latest_by_id.keys() - prev_rules_by_id.keys()),
            removed=sorted(prev_rules_by_id.keys() - latest_by_id.keys()),
            changed=sorted(
                k
                for k in prev_rules_by_id.keys() & latest_by_id.keys()
                if prev_rules_by_id[k] != latest_by_id[k]
            ),
        )
        if digest != self.baseline:
            require(revision > self.revision)
            self.handoff = self.latest = None
            if self.domain is not None and self.domain.name != domain.name:
                self.anchors.clear()
            self.scheduler = CheckOrder(self.mode, families=domain.families)
            self._source_digest = _digest(source) if source is not None else None
            self.baseline, self.revision, self.rules = digest, revision, rules
            self._rule_values = latest_by_id
            self.domain = domain
        return dict(
            decision="pending",
            schema=domain.receipt_schema,
            revision=revision,
            contract_sha256=digest,
            requirements=[r.id for r in rules],
            changes=changes,
            learning=self.scheduler.status(),
        )

    def _current(self):
        require(self.baseline is not None)
        if _digest(self._approved()) != self.baseline:
            raise Stale("requirements_changed")
        if (
            self.evidence_source is not None
            and _digest(_read(self.evidence_source)) != self._source_digest
        ):
            raise Stale("requirements_changed")

    def _snapshot(self):
        self._current()
        raw = _read(self.artifact)
        if self.handoff is None or _digest(raw) != self.handoff:
            raise Stale("handoff_required")
        return raw

    def _app(self, raw):
        if self.config.app_factory is None:
            return None
        app = self.config.app_factory(raw)
        require(callable(app))
        return app

    def _verify(self):
        self.latest = None
        raw = self._snapshot()
        domain = self.domain
        require(domain is not None)
        assert domain is not None
        table = domain.parse_artifact(raw)
        order = self.scheduler.serving_order
        report, row, defect, complete = domain.evaluate(
            table,
            order,
            self.anchors,
            # Each request starts with a fresh application instance. Scheduling
            # cannot carry application state between independent probes.
            make_app=(lambda: self._app(raw))
            if self.config.app_factory is not None
            else None,
            disclose=self.config.disclose,
        )
        require(self._snapshot() == raw)
        report["first_failure_probe"] = next(
            (
                i
                for i, failed in enumerate(
                    (b for family in order for b in row[family]), 1
                )
                if failed
            ),
            None,
        )
        # Require a one-to-one accounting of the original approved rules.
        # A shortened report or an unknown status cannot silently pass.
        rows = report["rules"]
        require(len(rows) == len(self.rules))
        require({r["id"] for r in rows} == {r.id for r in self.rules})
        require(all(r["status"] in ("verified_within_scope", "failed") for r in rows))
        passed = sum(r["status"] == "verified_within_scope" for r in rows)
        blocked = bool(report["unexpected_regions"]) or passed != len(self.rules)
        if not blocked:
            require(
                complete
                and all(type(r["checks"]) is int and r["checks"] > 0 for r in rows)
            )
        scope = (
            domain.scope_api
            if self.config.app_factory is not None
            else domain.scope_base
        )
        receipt_schema = domain.receipt_schema
        receipt = dict(
            schema=receipt_schema,
            revision=self.revision,
            contract_sha256=self.baseline,
            artifact_sha256=self.handoff,
            scope=scope,
            environment_sha256=stable_hash(self.config.environment),
            policy_sha256=stable_hash(
                [receipt_schema, order, sorted(self.anchors), scope]
            ),
            decision="block" if blocked else "accept_within_scope",
            probe_order=[domain.families[i] for i in order],
            confirmed_escapes=self.escapes,
            coverage=dict(
                mandatory=len(self.rules),
                verified=passed,
                source_bound=self._source_digest is not None,
            ),
            **report,
        )
        # Only complete, independently measured violations supply scheduling
        # feedback. Equivalent JSON encodings cannot fill a holdout twice.
        if complete:
            self.scheduler.observe(defect, row)
        receipt["learning"] = self.scheduler.status()
        receipt["receipt_id"] = stable_hash([secrets.token_hex(16), receipt])
        self.latest = deepcopy(receipt)
        return receipt

    def acceptance_gate(self, receipt_id, *, required_capabilities=()):
        """Bind signed Work Graph acceptance to this session's latest passing receipt.

        Files are compared byte-for-byte against the exact verified artifact. An
        API verifier is executed again on each acceptance, including retries.
        """
        from .handoff_acceptance_gate import HandoffAcceptanceGate

        with self.lock:
            self._snapshot()
            original = self._match(receipt_id)
            require(original["decision"] == "accept_within_scope")
            binding = (self.baseline, self.handoff)
            path = self.artifact.relative_to(self.root).as_posix()

        def current():
            with self.lock:
                self._snapshot()
                return (
                    binding == (self.baseline, self.handoff)
                    and self._match(receipt_id)["decision"] == "accept_within_scope"
                )

        def verify(request):
            nonlocal receipt_id
            with self.lock:
                require(binding == (self.baseline, self.handoff))
                raw = self._snapshot()
                require(request["files"] == {path: raw.decode("utf-8")})
                result = self._dispatch("signoff", receipt_id, "", None, "")
                receipt_id = result["receipt_id"]
                return {
                    "challenge": request["challenge"],
                    "candidate_sha256": request["candidate_sha256"],
                    "checks": {
                        "independent": result["decision"] == "accept_within_scope"
                    },
                }

        return HandoffAcceptanceGate(
            checks=("independent",),
            verifier=verify,
            current=current,
            verifier_id=stable_hash(
                [
                    binding,
                    path,
                    original["environment_sha256"],
                    original["policy_sha256"],
                    original["scope"],
                ]
            ),
            required_capabilities=required_capabilities,
        )

    def _match(self, receipt_id):
        require(
            self.latest is not None
            and type(receipt_id) is str
            and receipt_id == self.latest["receipt_id"]
        )
        return deepcopy(self.latest)

    def _finite_escape(self, raw, receipt_id, rule_id, probe_json):
        from .domain_oracles import _wsgi_json_get
        from .shipping_oracle import parse

        domain = self.domain
        require(domain is not None and self.config.app_factory is not None)
        require(self._match(receipt_id)["decision"] == "accept_within_scope")
        require(type(probe_json) is str and len(probe_json) <= 1024)
        probe = parse(probe_json.encode())
        spec = domain.spec
        if domain.name == "rbac.v1":
            require(
                type(probe) is dict and set(probe) == {"role", "resource", "action"}
            )
            r, q, a = probe["role"], probe["resource"], probe["action"]
            require(r in spec.roles and q in spec.resources and a in spec.actions)
            rid = (
                spec.pair_rule.get((r, q)) or spec.role_rule.get(r) or spec.rules[0].id
            )
            expected = (r, q, a) in spec.allowed
            path, query = "/check", f"role={r}&resource={q}&action={a}"

            def get():
                reply = _wsgi_json_get(self._app(raw), path, query)
                require(set(reply) == {"allow"} and type(reply["allow"]) is bool)
                return reply["allow"]
        else:
            require(domain.name == "state_machine.v1")
            require(type(probe) is dict and set(probe) == {"state", "event"})
            st, ev = probe["state"], probe["event"]
            require(st in spec.states and ev in spec.events)
            rid = spec.state_rule.get(st, spec.rules[0].id)
            expected = spec.transitions.get((st, ev))

            def get():
                reply = _wsgi_json_get(
                    self._app(raw), "/step", f"state={st}&event={ev}"
                )
                require(
                    set(reply) == {"next"}
                    and (reply["next"] is None or type(reply["next"]) is str)
                )
                return reply["next"]

        require(rid == rule_id)
        actual = get()
        require(self._snapshot() == raw)
        if actual == expected:
            return dict(decision="unconfirmed", receipt_id=receipt_id)
        self.latest = None
        require(get() == actual and self._snapshot() == raw)
        # Finite probes are already mandatory. An escape invalidates the prior
        # API receipt and must pass the full matrix/table again.
        self.escapes += 1
        self.scheduler = CheckOrder(self.mode, families=domain.families)
        result = dict(
            schema=domain.receipt_schema,
            decision="block",
            rule_id=rid,
            reason="reproduced_api_violation",
            prior_receipt=receipt_id,
            contract_sha256=self.baseline,
            artifact_sha256=self.handoff,
            regression_covered=True,
            confirmed_escapes=self.escapes,
            evidence_sha256=stable_hash([probe, expected, actual]),
            cause="undetermined",
        )
        if self.config.disclose:
            result.update(probe=probe, expected=expected, observed=actual)
        return result

    def _escape(self, raw, receipt_id, rule_id, subtotal):
        require(self.domain is not None and self.domain.name == "shipping.v1")
        receipt = self._match(receipt_id)
        require(receipt["decision"] == "accept_within_scope")
        require(self.config.app_factory is not None and cents(subtotal))
        rule = next(r for r in self.rules if r.id == rule_id)
        actual = http_fee(self._app(raw), rule.region, subtotal)
        require(self._snapshot() == raw)
        if actual == rule.expected(subtotal):
            return dict(
                decision="unconfirmed",
                receipt_id=receipt_id,
                contract_sha256=self.baseline,
                artifact_sha256=self.handoff,
            )
        self.latest = None
        require(http_fee(self._app(raw), rule.region, subtotal) == actual)
        require(self._snapshot() == raw)
        # Never evict a regression to make room for new observations.
        if len(self.anchors) >= 16 and subtotal not in self.anchors:
            self.exhausted = True
            raise ValueError
        self.anchors.add(subtotal)
        self.escapes += 1
        self.scheduler = CheckOrder(self.mode)
        return dict(
            decision="block",
            reason="reproduced_api_violation",
            schema=SCHEMA,
            contract_sha256=self.baseline,
            artifact_sha256=self.handoff,
            evidence_sha256=stable_hash(
                [rule_id, subtotal, actual, rule.expected(subtotal)]
            ),
            rule_id=rule_id,
            prior_receipt=receipt_id,
            regression_added=True,
            cause="undetermined",
            confirmed_escapes=self.escapes,
        )

    def _incomplete(self, reason):
        # These are the requested bindings, never a claim of verified contents.
        result = dict(
            schema=self.domain.receipt_schema if self.domain is not None else SCHEMA,
            decision="escalate",
            reason=reason,
            requested_contract_sha256=self.baseline,
            requested_artifact_sha256=self.handoff,
        )
        self.latest = self.handoff = None
        return result

    def run(self, action, receipt_id="", rule_id="", subtotal=None, probe_json=""):
        """Only receipt handles and untrusted probe suggestions cross MCP."""
        with self.lock:
            try:
                return self._dispatch(action, receipt_id, rule_id, subtotal, probe_json)
            except Stale as error:
                return self._incomplete(
                    "requirements_changed"
                    if str(error) == "requirements_changed"
                    else "handoff_required"
                )
            except Exception:
                # Avoid exposing paths, document content or runner errors.
                return self._incomplete("incomplete_or_invalid_evidence")

    def _dispatch(self, action, receipt_id, rule_id, subtotal, probe_json):
        if self.exhausted:
            return self._incomplete("regression_budget_exhausted")
        if action == "begin_task":
            self.handoff = self.latest = None
            return self._sync()
        if action == "sync_requirements":
            return self._sync()
        self._current()
        if action == "handoff":
            self.latest = None
            self.handoff = _digest(_read(self.artifact))
            self._current()
            return dict(
                decision="pending",
                artifact_sha256=self.handoff,
                contract_sha256=self.baseline,
            )
        if action in ("verify", "reverify"):
            return self._verify()
        raw = self._snapshot()
        if action == "report_escape":
            if self.domain is not None and self.domain.name != "shipping.v1":
                return self._finite_escape(raw, receipt_id, rule_id, probe_json)
            return self._escape(raw, receipt_id, rule_id, subtotal)
        result = self._match(receipt_id)
        if action == "signoff":
            # The server retrieves its own latest decision. A client cannot
            # resubmit edited evidence. Re-execute the API on the same bytes.
            if (
                self.config.app_factory is not None
                and result["decision"] == "accept_within_scope"
            ):
                return self._verify()
            return result
        require(action == "explain_decision")
        return result


class Stale(Exception):
    """A previously selected input is no longer current."""


Action = Literal[
    "begin_task",
    "sync_requirements",
    "handoff",
    "verify",
    "reverify",
    "report_escape",
    "signoff",
    "explain_decision",
]


def register_verification(mcp, root, config, *, engine=None):
    # The ordinary server supplies no shared engine. Preserve custom factories.
    factory = getattr(engine, "verification_session", None)
    session = (factory or VerificationSession)(root, config)

    from mcp.types import ToolAnnotations

    @mcp.tool(
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=config.read_approved is not None
            or config.app_factory is not None,
        )
    )
    def verify_handoff(
        action: Action,
        receipt_id: str = "",
        rule_id: str = "",
        subtotal: int | None = None,
        probe_json: str = "",
    ) -> str:
        """Check host-approved shipping, RBAC or state-machine rules. Call begin_task, handoff, verify, then signoff with receipt_id. After edits handoff again and reverify. Use sync_requirements for changed rules, explain_decision for the latest receipt, or report_escape with receipt_id, rule_id and subtotal in cents for shipping API violations. RBAC uses probe_json with role, resource and action. State machines use state and event. Scoped advice only."""
        return json.dumps(
            session.run(action, receipt_id, rule_id, subtotal, probe_json),
            allow_nan=False,
        )

    return session


def check_once(root, config):
    """Fresh CI verification. No prior success record or agent handoff is trusted."""
    try:
        session = VerificationSession(root, config)
        for action in ("begin_task", "handoff", "verify"):
            result = session.run(action)
            if result["decision"] != "pending":
                return result
    except Exception:
        pass
    return dict(decision="escalate", reason="verification_unavailable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "stdio", "release"])
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--evidence-source", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--learn", action="store_true", help="Legacy opt-in to adaptive verification"
    )
    modes.add_argument("--rsi-mode", choices=[mode.value for mode in RSIMode])
    parser.add_argument("--show-witness", action="store_true")
    parser.add_argument(
        "--summary", action="store_true", help="Only emit verdict and coverage counts"
    )
    parser.add_argument("--revision", type=int)
    parser.add_argument("--contract-sha256")
    parser.add_argument("--artifact-sha256")
    args = parser.parse_args()
    if args.summary and (args.mode == "stdio" or args.show_witness):
        parser.error("summary requires a check or release without witness disclosure")
    pins = (args.revision, args.contract_sha256, args.artifact_sha256)
    if args.mode == "release" and not all(pins):
        parser.error(
            "release requires --revision, --contract-sha256 and --artifact-sha256"
        )
    if args.mode != "release" and any(pin is not None for pin in pins):
        parser.error("approval pins require release mode")
    cfg = VerificationConfig(
        args.contract,
        args.artifact,
        learn=args.learn,
        disclose=args.show_witness,
        mode=args.rsi_mode,
        evidence_source=args.evidence_source,
    )
    root = Path.cwd().resolve()
    if args.mode in ("check", "release"):
        decision = check_once(root, cfg)
        if args.mode == "release" and decision["decision"] == "accept_within_scope":
            if pins != (
                decision["revision"],
                decision["contract_sha256"],
                decision["artifact_sha256"],
            ):
                decision = {
                    "decision": "escalate",
                    "reason": "release_binding_mismatch",
                }
        if args.summary:
            decision = {
                "decision": decision["decision"],
                "coverage": decision.get("coverage"),
            }
        print(json.dumps(decision, allow_nan=False))
        return {"accept_within_scope": 0, "block": 1}.get(decision["decision"], 2)
    from .mcp_sdk import load_fastmcp

    # Dedicated stdio mode avoids starting the project indexer or unrelated tools.
    server = load_fastmcp()("Entroly verification")
    try:
        register_verification(server, root, cfg)
    except Exception:
        parser.error("Invalid host verification configuration")
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
