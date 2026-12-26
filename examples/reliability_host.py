"""Optional customer/provider-side adapters. Run only in the trusted host.

Bring an authenticated HTTP client with a pinned provider base URL, credentials,
short timeouts, redirects disabled and no request logging. Never pass those to
an agent. The approval store is separate from the issue and the agent checkout.
No network request, browser launch or database connection happens at import.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import re
from urllib.parse import quote

from entroly.release_gate import Observation, Surface


@dataclass(frozen=True, repr=False)
class SourceVersion:
    provider: str
    identity: str
    updated: str
    content: bytes


def _version(provider, identity, updated, fields):
    if not all(type(s) is str and s.strip() for s in (identity, updated)):
        raise ValueError("incomplete source metadata")
    # Local comparison only. Do not log, persist or send these fingerprints to agents.
    raw = json.dumps(
        fields, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    return SourceVersion(provider, identity, updated, sha256(raw).digest())


def _data(response):
    if response.status_code != 200:
        raise ValueError("tracker unavailable")
    value = response.json()
    if type(value) is not dict or value.get("errors"):
        raise ValueError("incomplete tracker response")
    return value


def github_issue(client, owner, repo, number):
    if (
        type(number) is not int
        or number <= 0
        or not all(
            re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", s) for s in (owner, repo)
        )
    ):
        raise ValueError("invalid issue location")
    issue = _data(client.get(f"/repos/{owner}/{repo}/issues/{number}"))
    if "pull_request" in issue or issue["number"] != number:
        raise ValueError("unexpected issue")
    return _version(
        "github",
        issue["node_id"],
        issue["updated_at"],
        [issue["title"], issue["body"], issue["state"], issue["labels"]],
    )


def jira_issue(client, key, *, criteria=None):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*-[1-9][0-9]*", key):
        raise ValueError("invalid Jira key")
    fields = ["summary", "description", "status", "updated"]
    if criteria is not None:
        if not re.fullmatch(r"customfield_[0-9]+", criteria):
            raise ValueError("invalid acceptance field")
        fields.append(criteria)
    issue = _data(
        client.get(
            "/rest/api/3/issue/" + quote(key, safe=""),
            params={"fields": ",".join(fields)},
        )
    )
    if issue["key"] != key:
        raise ValueError("unexpected issue")
    return _version(
        "jira",
        issue["id"],
        issue["fields"]["updated"],
        [issue["fields"][k] for k in fields],
    )


def linear_issue(client, identifier):
    query = "query Current($id: String!) { issue(id: $id) { id identifier updatedAt title description state { id } } }"
    issue = _data(
        client.post("/graphql", json={"query": query, "variables": {"id": identifier}})
    )["data"]["issue"]
    if identifier not in (issue["id"], issue["identifier"]):
        raise ValueError("unexpected issue")
    return _version(
        "linear",
        issue["id"],
        issue["updatedAt"],
        [issue["title"], issue["description"], issue["state"]["id"]],
    )


def bound_reader(current_version, approved_pair):
    """Return approved bytes or opaque Approval only for the current source.

    approved_pair must return a host-approved (SourceVersion, value) pair.
    It must never automatically bless the latest issue. Each boundary re-reads
    the tracker. No fallback to cached passes on errors.
    """

    def read():
        expected, value = approved_pair()
        if type(expected) is not SourceVersion or current_version() != expected:
            raise ValueError("requirement approval needs refresh")
        return value

    return read


def _probe(rule, surface, read, expected):
    key = (rule, surface)

    # Compare JSON scalars or structures exactly, including True versus 1.
    def encode(value):
        return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))

    frozen = encode(expected)

    def check(approval, challenge):
        actual = read(approval)
        return Observation(challenge, approval, key, encode(actual) == frozen)

    return check


def web_text(rule, page_for, selector, expected):
    """Playwright sync API. Bind page_for to the approval's immutable build."""

    def read(approval):
        target = page_for(approval).locator(selector)
        if not target.is_visible():
            raise ValueError("element unavailable")
        return target.inner_text(timeout=5000)

    return _probe(rule, Surface.WEB, read, expected)


def mobile_text(rule, driver_for, accessibility_id, expected):
    """Appium driver. Insist on a single visible element."""

    def read(approval):
        elements = driver_for(approval).find_elements(
            "accessibility id", accessibility_id
        )
        if len(elements) != 1 or not elements[0].is_displayed():
            raise ValueError("ambiguous mobile observation")
        return elements[0].text

    return _probe(rule, Surface.MOBILE, read, expected)


def api_json(rule, client_for, path, expected, *, status=200):
    """Host-selected read-only endpoint on a pinned transport."""
    if not path.startswith("/") or path.startswith("//") or "\\" in path:
        raise ValueError("expected a local API path")

    def read(approval):
        response = client_for(approval).get(path)
        return [response.status_code, response.json()]

    return _probe(rule, Surface.API, read, [status, expected])


def database_value(rule, connection_for, select, params, expected):
    """Supply a read-only DB-API connection and a trusted parameterized query."""

    def read(approval):
        cursor = connection_for(approval).cursor()
        try:
            cursor.execute(select, params)
            rows = cursor.fetchmany(2)
            if len(rows) != 1 or len(rows[0]) != 1:
                raise ValueError("ambiguous database observation")
            return rows[0][0]
        finally:
            cursor.close()

    return _probe(rule, Surface.DATABASE, read, expected)


def contract_probe(rule, session_for):
    """Execute the existing domain oracle inside the authorized host."""

    def read(approval):
        session = session_for(approval)
        for action in ("begin_task", "handoff", "verify"):
            result = session.run(action)
            if action != "verify" and result["decision"] != "pending":
                raise ValueError("check unavailable")
        if result["decision"] == "block":
            return False
        if (
            result["decision"] != "accept_within_scope"
            or result["revision"] != approval.revision
            or not any(
                r["id"] == f"R{rule}" and r["status"] == "verified_within_scope"
                for r in result["rules"]
            )
        ):
            raise ValueError("missing requirement evidence")
        return True

    return _probe(rule, Surface.CONTRACT, read, True)


def contract_batch(session_for):
    """Verify one immutable local contract per phase in a fresh host session.

    Bind session_for to the approved candidate and contract. Stateful application
    probes and separate contracts must retain their independent executions.
    """

    def check(approval, challenges):
        session = session_for(approval)
        if session.config.app_factory is not None:
            raise ValueError("batch requires a local artifact")
        for action in ("begin_task", "handoff"):
            if session.run(action)["decision"] != "pending":
                raise ValueError("contract unavailable")
        report = session.run("verify")
        decision = report["decision"]
        if (
            decision not in ("accept_within_scope", "block")
            or report["revision"] != approval.revision
        ):
            raise ValueError("unverified contract")
        expected = {f"R{key[0]}" for key, _ in challenges}
        rows = report["rules"]
        if len(rows) != len(expected) or {row["id"] for row in rows} != expected:
            raise ValueError("contract coverage mismatch")
        passed = decision == "accept_within_scope"
        if passed and any(row["status"] != "verified_within_scope" for row in rows):
            raise ValueError("incomplete contract")
        # Preserve the single-probe behavior for global failures too.
        return tuple(
            Observation(nonce, approval, key, passed) for key, nonce in challenges
        )

    return check
