"""Synthetic reviewers. No agent, account, network service or device required."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import sqlite3
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from entroly.independent_verification import VerificationSession, VerificationConfig
from entroly.release_gate import Approval, Observation, ReleaseGate, Surface
from examples.reliability_host import (
    api_json,
    bound_reader,
    contract_batch,
    contract_probe,
    database_value,
    github_issue,
    jira_issue,
    linear_issue,
    mobile_text,
    web_text,
)


def approval(*surfaces):
    return Approval(
        uuid4(),
        1,
        uuid4(),
        uuid4(),
        uuid4(),
        tuple(uuid4() for _ in range(3)),
        frozenset({7}),
        frozenset((7, s) for s in surfaces),
    )


def reviewed(gate, record):
    ticket = gate.initial_ticket
    for actor in record.reviewers:
        result = gate.handoff(actor, ticket)
        ticket = result.ticket
    return result


KEY = (7, Surface.API)


def ok(record, nonce):
    return Observation(nonce, record, KEY, True)


def test_omissions_and_extra_coverage_are_refused():
    plan = approval(Surface.API)
    with pytest.raises(ValueError):
        replace(plan, requirements=frozenset({7, 8}))
    with pytest.raises(ValueError):
        replace(plan, reviewers=plan.reviewers * 2)
    with pytest.raises(ValueError):
        replace(plan, candidate="raw candidate")
    for probes in ({}, {KEY: ok, (8, Surface.API): ok}):
        with pytest.raises(ValueError):
            ReleaseGate(plan, lambda: plan, probes)


@pytest.mark.parametrize(
    "field", ["contract", "environment", "task", "candidate", "revision"]
)
def test_change_mid_handoff_revokes_ticket(field):
    record = approval(Surface.API)
    current = [record]
    gate = ReleaseGate(record, lambda: current[0], {KEY: ok})
    assert (
        gate.handoff(record.reviewers[1], gate.initial_ticket).decision
        == "wrong_reviewer"
    )
    ticket = gate.handoff(record.reviewers[0], gate.initial_ticket).ticket
    current[0] = replace(record, **{field: 2 if field == "revision" else uuid4()})
    assert gate.handoff(record.reviewers[1], ticket).decision == "stale"
    current[0] = record
    assert gate.handoff(record.reviewers[1], ticket).decision == "invalid_ticket"


@pytest.mark.parametrize(
    "change",
    [
        {"challenge": uuid4()},
        {"passed": 1},
        {"passed": None},
        {"check": (8, Surface.API)},
        {"approval": approval(Surface.API)},
    ],
)
def test_bad_evidence_abstains(change):
    record = approval(Surface.API)

    def check(a, n):
        return replace(ok(a, n), **change)

    gate = ReleaseGate(record, lambda: record, {KEY: check})
    assert reviewed(gate, record).decision == "unverifiable"


def test_repeated_or_changed_observations_cannot_release():
    record = approval(Surface.API)
    for replay in (True, False):
        issued = []

        def check(a, n):
            issued.append(Observation(n, a, KEY, len(issued) == 0))
            return issued[0] if replay else issued[-1]

        gate = ReleaseGate(record, lambda: record, {KEY: check})
        ticket = reviewed(gate, record).ticket
        assert gate.commit(ticket, lambda _: pytest.fail("released")).decision == (
            "unverifiable" if replay else "block"
        )


def test_snapshot_moves_during_check():
    record = approval(Surface.API)
    live = [record]

    def check(a, n):
        live[0] = replace(a, revision=2)
        return ok(a, n)

    gate = ReleaseGate(record, lambda: live[0], {KEY: check})
    assert reviewed(gate, record).decision == "stale"


def test_exactly_one_in_process_release_and_host_cas():
    record = approval(Surface.API)
    gate = ReleaseGate(record, lambda: record, {KEY: ok})
    assert (
        gate.commit(
            gate.initial_ticket, lambda _: pytest.fail("early release")
        ).decision
        == "invalid_ticket"
    )
    final = reviewed(gate, record)
    seen = []

    def commit(expected):
        seen.append(expected)
        return expected == record

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(lambda _: gate.commit(final.ticket, commit).decision, range(8))
        )
    assert (
        results.count("committed") == 1
        and results.count("invalid_ticket") == 7
        and seen == [record]
    )
    for value, expected in [(False, "commit_refused"), (1, "commit_unknown")]:
        gate = ReleaseGate(record, lambda: record, {KEY: ok})
        ticket = reviewed(gate, record).ticket
        assert gate.commit(ticket, lambda _: value).decision == expected
        assert gate.commit(ticket, commit).decision == "invalid_ticket"


def test_privacy_no_console_file_socket_or_exception_payload(monkeypatch, capsys):
    record = approval(Surface.API)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected I/O")

    def broken(*args):
        raise RuntimeError("private provider failure")

    with monkeypatch.context() as patch:
        for target in (
            "builtins.open",
            "io.open",
            "socket.socket",
            "socket.create_connection",
            "os.open",
        ):
            patch.setattr(target, forbidden)
        for probe in (ok, broken):
            gate = ReleaseGate(record, lambda: record, {KEY: probe})
            final = reviewed(gate, record)
            if probe is ok:
                assert gate.commit(final.ticket, lambda _: True).decision == "committed"
            else:
                assert final.decision == "unverifiable"
            assert "private" not in repr(final)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("provider", ["github", "jira", "linear"])
def test_issue_reapproval_is_required_even_when_legacy_tests_still_pass(
    provider, tmp_path
):
    state = {"title": "original", "online": True}

    def respond(req):
        if not state["online"]:
            return httpx.Response(503)
        if provider == "github":
            assert req.method == "GET" and req.url.path == "/repos/org/repo/issues/22"
            return httpx.Response(
                200,
                json=dict(
                    number=22,
                    node_id="stable",
                    updated_at="same-second",
                    title=state["title"],
                    body="",
                    state="open",
                    labels=[],
                ),
            )
        if provider == "jira":
            assert req.method == "GET" and req.url.path == "/rest/api/3/issue/REQ-22"
            return httpx.Response(
                200,
                json=dict(
                    id="stable",
                    key="REQ-22",
                    fields=dict(
                        summary="rate",
                        description=None,
                        status={},
                        updated="same-second",
                        customfield_33=state["title"],
                    ),
                ),
            )
        assert req.method == "POST" and req.url.path == "/graphql"
        assert json.loads(req.content)["variables"] == {"id": "REQ-22"}
        return httpx.Response(
            200,
            json={
                "data": {
                    "issue": dict(
                        id="stable",
                        identifier="REQ-22",
                        updatedAt="same-second",
                        title=state["title"],
                        description="",
                        state={"id": "open"},
                    )
                }
            },
        )

    with httpx.Client(
        transport=httpx.MockTransport(respond), base_url="https://tracker.invalid"
    ) as client:
        reader = {
            "github": lambda: github_issue(client, "org", "repo", 22),
            "jira": lambda: jira_issue(client, "REQ-22", criteria="customfield_33"),
            "linear": lambda: linear_issue(client, "REQ-22"),
        }[provider]

        def approved(revision, fee):
            return reader(), json.dumps(
                dict(
                    schema="shipping.v1",
                    approved=True,
                    revision=revision,
                    rules=[dict(id="R7", region="US", fee=fee, free_from=5000)],
                )
            ).encode()

        pair = approved(1, 399)
        artifact = tmp_path / "price.json"
        artifact.write_text('{"US":[[0,399],[5000,0]]}')
        session = VerificationSession(
            tmp_path,
            VerificationConfig(
                None, artifact, read_approved=bound_reader(reader, lambda: pair)
            ),
        )
        assert session.run("begin_task")["revision"] == 1
        session.run("handoff")
        passed = session.run("verify")
        assert passed["decision"] == "accept_within_scope"
        state["title"] = "raise fee"
        assert session.run("signoff", passed["receipt_id"])["decision"] == "escalate"
        pair = approved(2, 499)
        assert session.run("sync_requirements")["changes"]["changed"] == ["R7"]
        session.run("handoff")
        assert session.run("verify")["decision"] == "block"
        state["online"] = False
        assert session.run("sync_requirements")["decision"] == "escalate"


def test_contradiction_between_surfaces_stops_release(tmp_path):
    def app(env, start):
        start("200 OK", [("Content-Type", "application/json")])
        return [b'{"write":false}']

    db = sqlite3.connect(":memory:")
    db.execute("create table policy (role text, can_write int)")
    db.execute("insert into policy values ('viewer',0)")
    db.execute("pragma query_only=ON")
    element = SimpleNamespace(text="read", is_displayed=lambda: True)
    driver = SimpleNamespace(
        find_elements=lambda method, value: (
            [element] if (method, value) == ("accessibility id", "rights") else []
        )
    )
    target = SimpleNamespace(is_visible=lambda: True, inner_text=lambda timeout: "read")
    page = SimpleNamespace(locator=lambda selector: target)
    record = approval(*Surface)
    artifact = tmp_path / "rate.json"
    artifact.write_text('{"US":[[0,399],[5000,0]]}')
    raw = b'{"schema":"shipping.v1","approved":true,"revision":1,"rules":[{"id":"R7","region":"US","fee":399,"free_from":5000}]}'

    def session_for(_):
        return VerificationSession(
            tmp_path, VerificationConfig(None, artifact, read_approved=lambda: raw)
        )

    with httpx.Client(
        transport=httpx.WSGITransport(app=app), base_url="https://app.invalid"
    ) as api:
        probes = {
            (7, Surface.WEB): web_text(7, lambda _: page, "#rights", "read"),
            (7, Surface.MOBILE): mobile_text(7, lambda _: driver, "rights", "read"),
            KEY: api_json(7, lambda _: api, "/can_write", {"write": False}),
            (7, Surface.DATABASE): database_value(
                7,
                lambda _: db,
                "SELECT can_write FROM policy WHERE role=?",
                ("viewer",),
                0,
            ),
            (7, Surface.CONTRACT): contract_probe(7, session_for),
        }
        gate = ReleaseGate(record, lambda: record, probes)
        final = reviewed(gate, record)
        assert final.decision == "reviewed"
        element.text = "write"
        assert gate.commit(final.ticket, lambda _: pytest.fail("released")).failed == (
            (7, Surface.MOBILE),
        )
    db.close()


def test_real_web_dom_changes_after_review():
    import os

    chromium = os.environ.get("ENTROLY_TEST_CHROMIUM")
    if not chromium:
        pytest.skip("set ENTROLY_TEST_CHROMIUM to the browser executable")
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=chromium, headless=True)
        page = browser.new_page(offline=True)
        page.set_content('<main id="role">read</main>')
        record = approval(Surface.WEB)
        check = web_text(7, lambda _: page, "#role", "read")
        gate = ReleaseGate(record, lambda: record, {(7, Surface.WEB): check})
        final = reviewed(gate, record)
        assert final.decision == "reviewed"
        page.set_content('<main id="role">write</main>')
        assert (
            gate.commit(final.ticket, lambda _: pytest.fail("released")).decision
            == "block"
        )
        browser.close()


def multi_contract():
    return replace(
        approval(Surface.API),
        requirements=frozenset({7, 8}),
        checks=frozenset({KEY, (7, Surface.CONTRACT), (8, Surface.CONTRACT)}),
    )


@pytest.mark.parametrize(
    "mutation", ["none", "candidate", "revision", "coverage", "api"]
)
def test_grouped_contract_is_fresh_and_complete(tmp_path, mutation):
    record = multi_contract()
    artifact = tmp_path / "rates.json"
    artifact.write_text('{"US":[[0,399],[5000,0]],"CA":[[0,499],[5000,0]]}')
    source = dict(
        schema="shipping.v1",
        approved=True,
        revision=1,
        rules=[
            dict(id="R7", region="US", fee=399, free_from=5000),
            dict(id="R8", region="CA", fee=499, free_from=5000),
        ],
    )
    sessions = []
    api_calls = []

    def session_for(a):
        assert a == record
        sessions.append(a)
        cfg = VerificationConfig(
            None, artifact, read_approved=lambda: json.dumps(source).encode()
        )
        return VerificationSession(tmp_path, cfg)

    def api(a, nonce):
        api_calls.append(nonce)
        return Observation(nonce, a, KEY, mutation != "api" or len(api_calls) == 1)

    gate = ReleaseGate(
        record, lambda: record, {KEY: api}, contract_batch=contract_batch(session_for)
    )
    final = reviewed(gate, record)
    assert final.decision == "reviewed" and len(sessions) == len(api_calls) == 1
    if mutation == "candidate":
        artifact.write_text('{"US":[[0,399],[5000,0]],"CA":[[0,599],[5000,0]]}')
    if mutation == "revision":
        source["revision"] = 2
    if mutation == "coverage":
        source["rules"][1]["id"] = "R9"
    commits = []
    verdict = gate.commit(final.ticket, lambda a: commits.append(a) is None)
    assert len(sessions) == 2
    assert commits == ([record] if mutation == "none" else [])
    assert (
        verdict.decision
        == {
            "none": "committed",
            "candidate": "block",
            "revision": "unverifiable",
            "coverage": "unverifiable",
            "api": "block",
        }[mutation]
    )
    if mutation == "api":
        assert verdict.failed == (KEY,)


@pytest.mark.parametrize(
    "fault",
    ["missing", "extra", "duplicate", "wrong_order", "replay", "stale", "non_bool"],
)
def test_batch_refuses_malformed_or_old_evidence(fault):
    record = multi_contract()
    live = [record]
    prior = []

    def batch(a, challenges):
        rows = tuple(Observation(n, a, k, True) for k, n in challenges)
        if not prior:
            prior.append(rows)
            return rows
        if fault == "stale":
            live[0] = replace(a, candidate=uuid4())
        return {
            "missing": rows[:-1],
            "extra": rows + rows,
            "duplicate": (rows[0], rows[0]),
            "wrong_order": rows[::-1],
            "replay": prior[0],
            "stale": rows,
            "non_bool": (replace(rows[0], passed=1), rows[1]),
        }[fault]

    gate = ReleaseGate(record, lambda: live[0], {KEY: ok}, contract_batch=batch)
    final = reviewed(gate, record)
    assert final.decision == "reviewed"
    assert gate.commit(final.ticket, lambda _: pytest.fail("released")).decision == (
        "stale" if fault == "stale" else "unverifiable"
    )


def test_batch_cannot_hide_other_probes_or_execute_live_apps():
    record = multi_contract()
    batch = contract_batch(
        lambda _: SimpleNamespace(config=SimpleNamespace(app_factory=lambda: None))
    )
    for probes in ({}, {KEY: ok, (7, Surface.CONTRACT): ok}):
        with pytest.raises(ValueError):
            ReleaseGate(record, lambda: record, probes, contract_batch=batch)
    gate = ReleaseGate(record, lambda: record, {KEY: ok}, contract_batch=batch)
    assert reviewed(gate, record).decision == "unverifiable"
