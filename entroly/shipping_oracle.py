"""Independent shipping-rule oracle and bounded probes for local tariff artifacts."""

from __future__ import annotations

import io
import json
import re
from bisect import bisect_right
from dataclasses import dataclass
from wsgiref.util import setup_testing_defaults

from .context_receipts.models import stable_hash
from .verification_order import FAMILIES, ORDERS

MAX_CENTS = 100_000_000
MAX_RULES = 16
MAX_TIERS = 32


def require(ok):
    if not ok:
        raise ValueError("invalid verification input")


def _pairs(entries):
    result = dict(entries)
    require(len(entries) == len(result))
    return result


def parse(raw):
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs)


def cents(value):
    return type(value) is int and 0 <= value <= MAX_CENTS


@dataclass(frozen=True)
class Rule:
    id: str
    region: str
    free_from: int
    fee: int

    def expected(self, subtotal):
        return self.fee if subtotal < self.free_from else 0


def approved(raw):
    obj = parse(raw)
    require(
        type(obj) is dict and set(obj) == {"schema", "revision", "approved", "rules"}
    )
    require(obj["schema"] == "shipping.v1" and obj["approved"] is True)
    rev = obj["revision"]
    require(type(rev) is int and 0 < rev < 2**53)
    rows = obj["rules"]
    require(type(rows) is list and 1 <= len(rows) <= MAX_RULES)
    rules = []
    for item in rows:
        require(
            type(item) is dict and set(item) == {"id", "region", "free_from", "fee"}
        )
        rule = Rule(**item)
        require(re.fullmatch(r"R[1-9][0-9]{0,5}", rule.id))
        require(re.fullmatch(r"[A-Z]{2}", rule.region))
        require(cents(rule.free_from) and rule.free_from > 0)
        require(cents(rule.fee) and rule.fee > 0)
        rules.append(rule)
    require(len({r.id for r in rules}) == len({r.region for r in rules}) == len(rules))
    return rev, tuple(rules)


def tariff(raw):
    obj = parse(raw)
    require(type(obj) is dict and len(obj) <= MAX_RULES)
    for region, tiers in obj.items():
        require(re.fullmatch("[A-Z]{2}", region))
        require(type(tiers) is list and 1 <= len(tiers) <= MAX_TIERS)
        last = -1
        for pair in tiers:
            require(type(pair) is list and len(pair) == 2 and all(map(cents, pair)))
            require(pair[0] > last)
            last = pair[0]
        require(tiers[0][0] == 0)
    return obj


def probes(rule, tiers, anchors):
    # Both functions are piecewise constant on the common refinement. Zero,
    # the approved threshold and every tier start cover every such interval.
    # Extra boundary neighbours also exercise a host's optional HTTP handler.
    seen = set()
    families = []
    for points in (
        [rule.free_from],
        [rule.free_from - 1],
        [0, MAX_CENTS, min(rule.free_from + 1, MAX_CENTS)],
        sorted(
            {p for start, _ in tiers for p in (start, max(0, start - 1))} | set(anchors)
        ),
    ):
        family = tuple(p for p in dict.fromkeys(points) if p not in seen)
        seen.update(family)
        families.append(family)
    return families


def http_fee(app, region, subtotal):
    """Call a trusted in-process WSGI test application, without a listener."""
    env = {}
    setup_testing_defaults(env)
    env.update(
        REQUEST_METHOD="GET",
        PATH_INFO="/quote",
        QUERY_STRING=f"region={region}&subtotal={subtotal}",
    )
    env["wsgi.errors"] = io.StringIO()
    statuses = []

    def start_response(status, headers, exc_info=None):
        require(not statuses and status == "200 OK" and exc_info is None)
        statuses.append(status)

    response = app(env, start_response)
    data = bytearray()
    try:
        for i, chunk in enumerate(response):
            require(i < 16 and type(chunk) is bytes and len(data) + len(chunk) <= 1024)
            data.extend(chunk)
    finally:
        if hasattr(response, "close"):
            response.close()
    require(len(statuses) == 1)
    item = parse(data)
    require(type(item) is dict and set(item) == {"fee"} and cents(item["fee"]))
    return item["fee"]


def evaluate(rules, table, order, anchors, *, make_app=None, disclose=False):
    """Return scoped observations and per-family numeric failure bits."""
    # The scheduler cannot omit, duplicate or invent a probe family.
    require(type(order) is tuple and order in ORDERS and len(FAMILIES) == 4)
    rows = [bytearray() for _ in FAMILIES]
    defects = []
    evidence = []
    findings = {}
    counts = dict.fromkeys((r.id for r in rules), 0)
    for rule in rules:
        if rule.region not in table:
            findings[rule.id] = dict(reason="missing_region")
    unexpected = len(table.keys() - {r.region for r in rules})
    for index in order:
        for rule in rules:
            if rule.region not in table:
                continue
            tiers = table[rule.region]
            points = probes(rule, tiers, anchors)[index]
            for point in points:
                target = rule.expected(point)
                observed = tiers[bisect_right(tiers, [point, MAX_CENTS]) - 1][1]
                actual = (
                    http_fee(make_app(), rule.region, point)
                    if make_app is not None
                    else None
                )
                if actual is not None and target != actual:
                    # A transient or inconsistent observation cannot confirm a defect.
                    require(actual == http_fee(make_app(), rule.region, point))
                failed = observed != target or (actual is not None and actual != target)
                counts[rule.id] += 1
                rows[index].append(int(failed))
                evidence.append((rule.id, point, target, observed, actual))
                if failed:
                    defects.append((rule.id, point))
                if failed and rule.id not in findings:
                    finding = dict(
                        reason="fee_mismatch",
                        family=FAMILIES[index],
                        probe=counts[rule.id],
                        tariff_failed=observed != target,
                        api_failed=actual is not None and actual != target,
                    )
                    if disclose:
                        finding.update(
                            subtotal=point, expected=target, tariff=observed, api=actual
                        )
                    findings[rule.id] = finding
    report = dict(
        checks=len(evidence),
        evidence_sha256=stable_hash(evidence),
        unexpected_regions=unexpected,
        rules=[
            dict(
                id=r.id,
                checks=counts[r.id],
                status="failed" if r.id in findings else "verified_within_scope",
                finding=findings.get(r.id),
            )
            for r in rules
        ],
    )
    # Group similar failures by the earliest violated rule/amount, independent
    # of the scheduler or the particular wrong fee the agent happened to use.
    return (
        report,
        tuple(bytes(b) for b in rows),
        stable_hash(min(defects, default=None)),
    )
