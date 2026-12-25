"""Finite-complete multi-domain contract oracles for independent verification.

Supports:
- ``shipping.v1`` (delegates to ``shipping_oracle`` piecewise-interval proof)
- ``rbac.v1`` (exhaustive finite role x resource x action matrix + WSGI ``/check``)
- ``state_machine.v1`` (exhaustive finite state x event transition closure + WSGI ``/step``)
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import json
import re
from typing import Any, Callable
from wsgiref.util import setup_testing_defaults

from . import shipping_oracle
from .context_receipts.models import stable_hash
from .shipping_oracle import parse, require
from .verification_order import FAMILIES as SHIPPING_FAMILIES, ORDERS

MAX_DIM = 16
MAX_DOMAIN_RULES = 64
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.:-]{0,63}")
_RULE_ID_RE = re.compile(r"R[1-9][0-9]{0,5}")

RBAC_SCHEMA = "entroly.rbac-verification.v1"
RBAC_FAMILIES = ("grants", "escalation", "cross_resource", "default_deny")

SM_SCHEMA = "entroly.state-machine-verification.v1"
SM_FAMILIES = (
    "valid_transitions",
    "terminal_locks",
    "forbidden_shortcuts",
    "illegal_events",
)


@dataclass(frozen=True)
class RuleStub:
    id: str


@dataclass(frozen=True)
class LoadedDomain:
    name: str
    receipt_schema: str
    scope_base: str
    scope_api: str
    families: tuple[str, str, str, str]
    revision: int
    rules: tuple[Any, ...]
    spec: Any
    parse_artifact: Callable[[bytes], Any]
    evaluate: Callable[..., tuple[dict[str, Any], tuple[bytes, ...], str, bool]]


def _require_ident_list(
    items: Any, *, max_len: int = MAX_DIM, allow_empty: bool = False
) -> tuple[str, ...]:
    require(type(items) is list)
    if allow_empty:
        require(len(items) <= max_len)
    else:
        require(1 <= len(items) <= max_len)
    for item in items:
        require(type(item) is str and bool(_IDENT_RE.fullmatch(item)))
    require(len(set(items)) == len(items))
    return tuple(items)


def _wsgi_json_get(app: Callable, path_info: str, query_string: str) -> dict[str, Any]:
    env: dict[str, Any] = {}
    setup_testing_defaults(env)
    env.update(
        REQUEST_METHOD="GET",
        PATH_INFO=path_info,
        QUERY_STRING=query_string,
    )
    env["wsgi.errors"] = io.StringIO()
    statuses: list[str] = []

    def start_response(status: str, _headers: Any, exc_info: Any = None) -> None:
        require(not statuses and status == "200 OK" and exc_info is None)
        statuses.append(status)

    response = app(env, start_response)
    data = bytearray()
    try:
        for idx, chunk in enumerate(response):
            require(
                idx < 16 and type(chunk) is bytes and len(data) + len(chunk) <= 1024
            )
            data.extend(chunk)
    finally:
        if hasattr(response, "close"):
            response.close()
    require(len(statuses) == 1)
    parsed = parse(bytes(data))
    require(type(parsed) is dict)
    return parsed


# ── rbac.v1 ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _RBACSpec:
    roles: tuple[str, ...]
    resources: tuple[str, ...]
    actions: tuple[str, ...]
    rules: tuple[RuleStub, ...]
    allowed: frozenset[tuple[str, str, str]]
    pair_rule: dict[tuple[str, str], str]
    role_rule: dict[str, str]


def _load_rbac(obj: dict[str, Any], rev: int) -> LoadedDomain:
    require(
        set(obj)
        == {"schema", "revision", "approved", "roles", "resources", "actions", "rules"}
    )
    roles = _require_ident_list(obj["roles"])
    resources = _require_ident_list(obj["resources"])
    actions = _require_ident_list(obj["actions"])
    raw_rules = obj["rules"]
    require(type(raw_rules) is list and 1 <= len(raw_rules) <= MAX_DOMAIN_RULES)

    role_set, res_set, act_set = set(roles), set(resources), set(actions)
    stubs: list[RuleStub] = []
    allowed: set[tuple[str, str, str]] = set()
    pair_rule: dict[tuple[str, str], str] = {}
    role_rule: dict[str, str] = {}
    seen_ids: set[str] = set()

    for item in raw_rules:
        require(type(item) is dict and set(item) == {"id", "role", "resource", "allow"})
        rid, role, res = item["id"], item["role"], item["resource"]
        require(
            type(rid) is str
            and bool(_RULE_ID_RE.fullmatch(rid))
            and rid not in seen_ids
        )
        require(role in role_set and res in res_set)
        require((role, res) not in pair_rule)
        allow_list = _require_ident_list(item["allow"], allow_empty=True)
        require(set(allow_list) <= act_set)
        seen_ids.add(rid)
        stubs.append(RuleStub(rid))
        pair_rule[(role, res)] = rid
        role_rule.setdefault(role, rid)
        for act in allow_list:
            allowed.add((role, res, act))

    spec = _RBACSpec(
        roles=roles,
        resources=resources,
        actions=actions,
        rules=tuple(stubs),
        allowed=frozenset(allowed),
        pair_rule=pair_rule,
        role_rule=role_rule,
    )

    def parse_artifact(raw: bytes) -> dict[str, dict[str, tuple[str, ...]]]:
        art = parse(raw)
        require(type(art) is dict and len(art) <= MAX_DIM * 2)
        cleaned: dict[str, dict[str, tuple[str, ...]]] = {}
        for role, res_map in art.items():
            require(type(role) is str and bool(_IDENT_RE.fullmatch(role)))
            require(type(res_map) is dict and len(res_map) <= MAX_DIM * 2)
            inner: dict[str, tuple[str, ...]] = {}
            for res, acts in res_map.items():
                require(type(res) is str and bool(_IDENT_RE.fullmatch(res)))
                act_tup = _require_ident_list(acts, allow_empty=True)
                inner[res] = act_tup
            cleaned[role] = inner
        return cleaned

    def evaluate_rbac(
        table: dict[str, dict[str, tuple[str, ...]]],
        order: tuple[int, ...],
        _anchors: set[int],
        *,
        make_app: Callable | None = None,
        disclose: bool = False,
    ) -> tuple[dict[str, Any], tuple[bytes, ...], str, bool]:
        require(type(order) is tuple and order in ORDERS and len(RBAC_FAMILIES) == 4)

        unexpected = len(set(table) - role_set)
        missing_roles = set(roles) - set(table)
        for r_key, res_map in table.items():
            if r_key in role_set:
                unexpected += len(set(res_map) - res_set)
                for rs_key, acts in res_map.items():
                    if rs_key in res_set:
                        unexpected += len(set(acts) - act_set)

        res_granted_actions = {
            rs: {a for (_r, r_s, a) in spec.allowed if r_s == rs}
            for rs in spec.resources
        }
        role_active_res = {
            r: {r_s for (r_l, r_s, _a) in spec.allowed if r_l == r} for r in spec.roles
        }

        buckets: list[list[tuple[str, str, str, bool]]] = [[], [], [], []]
        for role in spec.roles:
            for res in spec.resources:
                for act in spec.actions:
                    triple = (role, res, act)
                    if triple in spec.allowed:
                        buckets[0].append((*triple, True))
                    elif (
                        res in role_active_res[role] and act in res_granted_actions[res]
                    ):
                        buckets[1].append((*triple, False))
                    elif (
                        res not in role_active_res[role]
                        and act in res_granted_actions[res]
                    ):
                        buckets[2].append((*triple, False))
                    else:
                        buckets[3].append((*triple, False))

        rows = [bytearray() for _ in RBAC_FAMILIES]
        defects: list[tuple[str, str, str]] = []
        evidence: list[tuple[str, str, str, bool, bool, bool | None]] = []
        findings: dict[str, dict[str, Any]] = {}
        counts = dict.fromkeys((r.id for r in spec.rules), 0)

        for role in missing_roles:
            rid = spec.role_rule.get(role, spec.rules[0].id)
            findings.setdefault(rid, {"reason": "missing_role"})

        def wsgi_allow(role: str, res: str, act: str) -> bool:
            assert make_app is not None
            reply = _wsgi_json_get(
                make_app(),
                "/check",
                f"role={role}&resource={res}&action={act}",
            )
            require(set(reply) == {"allow"} and type(reply["allow"]) is bool)
            return reply["allow"]

        for fam_idx in order:
            for role, res, act, expected in buckets[fam_idx]:
                rid = (
                    spec.pair_rule.get((role, res))
                    or spec.role_rule.get(role)
                    or spec.rules[0].id
                )
                if role not in table:
                    continue
                observed = act in table[role].get(res, ())
                actual = wsgi_allow(role, res, act) if make_app is not None else None
                if actual is not None and actual != expected:
                    require(actual == wsgi_allow(role, res, act))
                failed = (observed != expected) or (
                    actual is not None and actual != expected
                )
                counts[rid] += 1
                rows[fam_idx].append(int(failed))
                evidence.append((role, res, act, expected, observed, actual))
                if failed:
                    defects.append((role, res, act))
                if failed and rid not in findings:
                    finding: dict[str, Any] = {
                        "reason": "permission_mismatch",
                        "family": RBAC_FAMILIES[fam_idx],
                        "probe": counts[rid],
                        "artifact_failed": observed != expected,
                        "api_failed": actual is not None and actual != expected,
                    }
                    if disclose:
                        finding.update(
                            role=role,
                            resource=res,
                            action=act,
                            expected=expected,
                            observed=observed,
                            api=actual,
                        )
                    findings[rid] = finding

        report = {
            "checks": len(evidence),
            "evidence_sha256": stable_hash(evidence),
            "unexpected_regions": unexpected,
            "rules": [
                {
                    "id": r.id,
                    "checks": counts[r.id],
                    "status": "failed" if r.id in findings else "verified_within_scope",
                    "finding": findings.get(r.id),
                }
                for r in spec.rules
            ],
        }
        complete = (unexpected == 0) and not missing_roles
        return (
            report,
            tuple(bytes(b) for b in rows),
            stable_hash(min(defects, default=None)),
            complete,
        )

    return LoadedDomain(
        name="rbac.v1",
        receipt_schema=RBAC_SCHEMA,
        scope_base="rbac_only",
        scope_api="rbac_and_sampled_api",
        families=RBAC_FAMILIES,
        revision=rev,
        rules=spec.rules,
        spec=spec,
        parse_artifact=parse_artifact,
        evaluate=evaluate_rbac,
    )


# ── state_machine.v1 ─────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _SMSpec:
    states: tuple[str, ...]
    events: tuple[str, ...]
    initial: str
    terminal: frozenset[str]
    rules: tuple[RuleStub, ...]
    transitions: dict[tuple[str, str], str]
    state_rule: dict[str, str]


def _load_state_machine(obj: dict[str, Any], rev: int) -> LoadedDomain:
    require(
        set(obj)
        == {
            "schema",
            "revision",
            "approved",
            "states",
            "events",
            "initial",
            "terminal",
            "rules",
        }
    )
    states = _require_ident_list(obj["states"])
    events = _require_ident_list(obj["events"])
    state_set, event_set = set(states), set(events)
    initial = obj["initial"]
    require(type(initial) is str and initial in state_set)
    terminal = _require_ident_list(obj["terminal"], allow_empty=True)
    require(set(terminal) <= state_set)
    term_set = frozenset(terminal)

    raw_rules = obj["rules"]
    require(type(raw_rules) is list and 1 <= len(raw_rules) <= MAX_DOMAIN_RULES)

    stubs: list[RuleStub] = []
    transitions: dict[tuple[str, str], str] = {}
    state_rule: dict[str, str] = {}
    seen_ids: set[str] = set()

    for item in raw_rules:
        require(type(item) is dict and set(item) == {"id", "from_state", "transitions"})
        rid, frm, trans = item["id"], item["from_state"], item["transitions"]
        require(
            type(rid) is str
            and bool(_RULE_ID_RE.fullmatch(rid))
            and rid not in seen_ids
        )
        require(frm in state_set and frm not in term_set and frm not in state_rule)
        require(type(trans) is dict and 1 <= len(trans) <= MAX_DIM)
        seen_ids.add(rid)
        stubs.append(RuleStub(rid))
        state_rule[frm] = rid
        for ev, dst in trans.items():
            require(ev in event_set and type(dst) is str and dst in state_set)
            transitions[(frm, ev)] = dst

    spec = _SMSpec(
        states=states,
        events=events,
        initial=initial,
        terminal=term_set,
        rules=tuple(stubs),
        transitions=transitions,
        state_rule=state_rule,
    )

    def parse_artifact(raw: bytes) -> dict[str, Any]:
        art = parse(raw)
        require(type(art) is dict and set(art) == {"initial", "transitions"})
        init_val = art["initial"]
        require(type(init_val) is str and bool(_IDENT_RE.fullmatch(init_val)))
        raw_t = art["transitions"]
        require(type(raw_t) is dict and len(raw_t) <= MAX_DIM * 2)
        clean_t: dict[str, dict[str, str]] = {}
        for st_name, ev_map in raw_t.items():
            require(type(st_name) is str and bool(_IDENT_RE.fullmatch(st_name)))
            require(type(ev_map) is dict and len(ev_map) <= MAX_DIM * 2)
            inner: dict[str, str] = {}
            for ev_name, dst_name in ev_map.items():
                require(
                    type(ev_name) is str
                    and bool(_IDENT_RE.fullmatch(ev_name))
                    and type(dst_name) is str
                    and bool(_IDENT_RE.fullmatch(dst_name))
                )
                inner[ev_name] = dst_name
            clean_t[st_name] = inner
        return {"initial": init_val, "transitions": clean_t}

    def evaluate_sm(
        artifact: dict[str, Any],
        order: tuple[int, ...],
        _anchors: set[int],
        *,
        make_app: Callable | None = None,
        disclose: bool = False,
    ) -> tuple[dict[str, Any], tuple[bytes, ...], str, bool]:
        require(type(order) is tuple and order in ORDERS and len(SM_FAMILIES) == 4)
        art_init: str = artifact["initial"]
        art_trans: dict[str, dict[str, str]] = artifact["transitions"]

        unexpected = int(art_init not in state_set) + len(set(art_trans) - state_set)
        for st_key, ev_map in art_trans.items():
            if st_key in state_set:
                unexpected += len(set(ev_map) - event_set)
                for dst_val in ev_map.values():
                    if dst_val not in state_set:
                        unexpected += 1

        active_events = {ev for (_s, ev) in spec.transitions}
        buckets: list[list[tuple[str, str, str | None]]] = [[], [], [], []]
        buckets[0].append((None, "", spec.initial))
        for st in spec.states:
            for ev in spec.events:
                if (st, ev) in spec.transitions:
                    buckets[0].append((st, ev, spec.transitions[(st, ev)]))
                elif st in spec.terminal:
                    buckets[1].append((st, ev, None))
                elif ev in active_events:
                    buckets[2].append((st, ev, None))
                else:
                    buckets[3].append((st, ev, None))

        rows = [bytearray() for _ in SM_FAMILIES]
        defects: list[tuple[str, str]] = []
        evidence: list[tuple[str, str, str | None, str | None, str | None]] = []
        findings: dict[str, dict[str, Any]] = {}
        counts = dict.fromkeys((r.id for r in spec.rules), 0)

        def wsgi_step(st: str, ev: str) -> str | None:
            assert make_app is not None
            reply = _wsgi_json_get(make_app(), "/step", f"state={st}&event={ev}")
            require(
                set(reply) == {"next"}
                and (reply["next"] is None or type(reply["next"]) is str)
            )
            return reply["next"]

        for fam_idx in order:
            for st, ev, expected in buckets[fam_idx]:
                rid = spec.state_rule.get(st, spec.rules[0].id)
                if st is None:
                    observed: str | None = art_init
                    actual = None
                else:
                    observed = art_trans.get(st, {}).get(ev)
                    actual = wsgi_step(st, ev) if make_app is not None else None
                    if make_app is not None and actual != expected:
                        require(actual == wsgi_step(st, ev))
                api_failed = (
                    make_app is not None and st is not None and actual != expected
                )
                failed = (observed != expected) or api_failed
                counts[rid] += 1
                rows[fam_idx].append(int(failed))
                evidence.append((st, ev, expected, observed, actual))
                if failed:
                    defects.append((st, ev))
                if failed and rid not in findings:
                    finding: dict[str, Any] = {
                        "reason": "transition_mismatch",
                        "family": SM_FAMILIES[fam_idx],
                        "probe": counts[rid],
                        "artifact_failed": observed != expected,
                        "api_failed": api_failed,
                    }
                    if disclose:
                        finding.update(
                            from_state=st,
                            event=ev,
                            expected=expected,
                            observed=observed,
                            api=actual,
                        )
                    findings[rid] = finding

        report = {
            "checks": len(evidence),
            "evidence_sha256": stable_hash(evidence),
            "unexpected_regions": unexpected,
            "rules": [
                {
                    "id": r.id,
                    "checks": counts[r.id],
                    "status": "failed" if r.id in findings else "verified_within_scope",
                    "finding": findings.get(r.id),
                }
                for r in spec.rules
            ],
        }
        complete = unexpected == 0
        return (
            report,
            tuple(bytes(b) for b in rows),
            stable_hash(min(defects, default=None, key=repr)),
            complete,
        )

    return LoadedDomain(
        name="state_machine.v1",
        receipt_schema=SM_SCHEMA,
        scope_base="state_machine_only",
        scope_api="state_machine_and_sampled_api",
        families=SM_FAMILIES,
        revision=rev,
        rules=spec.rules,
        spec=spec,
        parse_artifact=parse_artifact,
        evaluate=evaluate_sm,
    )


def load_contract_domain(raw: bytes) -> LoadedDomain:
    """Parse and validate an external approved contract across supported domains."""
    obj = parse(raw)
    require(type(obj) is dict and obj.get("approved") is True)
    rev = obj.get("revision")
    require(type(rev) is int and 0 < rev < 2**53)
    schema = obj.get("schema")
    if schema == "shipping.v1":
        s_rev, s_rules = shipping_oracle.approved(raw)

        def eval_shipping(
            table: Any,
            order: tuple[int, ...],
            anchors: set[int],
            *,
            make_app: Callable | None = None,
            disclose: bool = False,
        ) -> tuple[dict[str, Any], tuple[bytes, ...], str, bool]:
            rep, row, defect = shipping_oracle.evaluate(
                s_rules,
                table,
                order,
                anchors,
                make_app=make_app,
                disclose=disclose,
            )
            complete = (not rep["unexpected_regions"]) and len(table) == len(s_rules)
            return rep, row, defect, complete

        return LoadedDomain(
            name="shipping.v1",
            receipt_schema="entroly.shipping-verification.v1",
            scope_base="tariff_only",
            scope_api="tariff_and_sampled_api",
            families=SHIPPING_FAMILIES,
            revision=s_rev,
            rules=s_rules,
            spec=s_rules,
            parse_artifact=shipping_oracle.tariff,
            evaluate=eval_shipping,
        )
    if schema == "rbac.v1":
        return _load_rbac(obj, rev)
    if schema == "state_machine.v1":
        return _load_state_machine(obj, rev)
    require(False)
    raise AssertionError("unreachable")
