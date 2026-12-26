# Cross-agent review and release

Use the [master personas](../reliability-master-personas.md) to assign responsibilities. The following integrations are opt-in. The host owns approval, identity and deployment.

## Capture and refresh decisions

Keep a protected mapping from a tracker snapshot to the approved contract bytes or an opaque Approval. Use the customer-side examples in [reliability_host.py](../../examples/reliability_host.py) with a read-only authenticated client, fixed service origin, disabled redirects and bounded timeouts. Use github_issue, jira_issue or linear_issue. Include the Jira acceptance field when relevant. Bind the snapshot at approval time, never automatically on a read.

~~~python
from pathlib import Path
from examples.reliability_host import bound_reader, github_issue
from entroly.independent_verification import VerificationConfig
from entroly.server import create_mcp_server

# The host supplies the authenticated client and protected lookup.
def verification_server(client, approved_pair):
    fresh = bound_reader(lambda: github_issue(client, "org", "repo", 42), approved_pair)
    config = VerificationConfig(None, Path("policy.json"), read_approved=fresh)
    return create_mcp_server(verification=config)
~~~

Here approved_pair() returns the previously authorized (SourceVersion, contract_bytes). The reader compares the live issue to that snapshot at verification boundaries. An edit, unreadable source or unknown approval stops verification. Update the approved mapping through a separate authority with a higher revision and start fresh. Changes outside watched fields, unrecorded decisions and stale upstream reads may escape detection. This is polling at boundaries. No webhook or automatic natural-language interpretation is installed.

## Verify the candidate

See [independent verification](independent-verification.md) for the three supported contract schemas and tool actions. A local private stdio process may instead set ENTROLY_SOURCE to the project root and supply both ENTROLY_VERIFICATION_CONTRACT and ENTROLY_VERIFICATION_ARTIFACT. Keep the contract outside the writable root. Give each task an isolated server. For signed Work Graph acceptance, pass session.acceptance_gate(receipt["receipt_id"], required_capabilities=...) to accept_handoff along with exact repository-relative candidate text, authenticated successor capabilities and require_matching_workspace=True. See [the signed retry test](../../tests/test_handoff_authority.py). A historical success cannot authorize a gated retry with missing or stale evidence.

For file-based verification, use a trusted installation outside the candidate directory. Run in an immutable build snapshot with host-pinned revision and lowercase SHA-256 hex values over the exact approved file bytes. Never derive approval pins from untrusted files during release.

~~~sh
python -I -B -m entroly.independent_verification release \
  --contract /trusted/approved.json --artifact policy.json \
  --revision "$APPROVED_REV" --contract-sha256 "$APPROVED_CONTRACT" \
  --artifact-sha256 "$APPROVED_ARTIFACT"
~~~

Exit 0 indicates an in-scope pass with matching pins. Exit 1 indicates a business rule violation. Treat every other result as unresolved. This command only checks files. It cannot detect a newer external decision without host synchronization.

## Require independent observations through release

1. Create an Approval with fresh random UUIDv4 references for task, contract, candidate, environment and ordered reviewers. Assign positive integer rule IDs and enumerate every required (rule, Surface) pair. The host must bind references to immutable objects and enforce monotonic revisions across restarts.
2. Provide ReleaseGate with the approval, a fresh current reader and exactly one independent probe per required pair. For a tracker-backed opaque gate the approved pair contains an Approval. Use the example web_text, mobile_text, api_json, database_value or contract_probe behind the host boundary. Bind every adapter to the same candidate and environment. Limit database access to a read-only connection and a trusted parameterized query. Pin browser, device and API destinations.
3. Pass initial_ticket to handoff with the authenticated first reviewer. Deliver each returned ticket privately to the next authorized actor. The final reviewer triggers independent checks. Only a reviewed result can proceed to commit. A changed candidate, environment or approval requires a new review.
4. Call gate.commit(ticket, commit_if_current). It runs checks again. The host callback must atomically compare the latest approval, promote the exact immutable build and deduplicate across processes. A tracker read followed by a separate deployment is insufficient. If atomic promotion is unavailable, keep the gate in evaluation mode. Reconcile commit_unknown against the host ledger before taking any further action.

For runnable examples see [gate tests](../../tests/test_release_gate.py) and [integration tests](../../tests/test_reliability_integration.py). No CI policy or deployment target is changed automatically.

## Privacy and scope

The release protocol uses random references, revisions, rule numbers, surfaces and check outcomes. Counts, order and timing can still reveal metadata. Local file verification and host examples read raw data. Callbacks in the same interpreter provide no process isolation. For strict separation, place readers, probes and sensitive logs in the customer's authorized service and expose only the opaque protocol over authenticated IPC. Keep source fingerprints private. Product-wide zero access, live provider behavior and arbitrary semantic correctness remain unverified.

## Reproduce and roll back

Run from the patched source tree with project test and MCP dependencies, httpx and Playwright installed. Set ENTROLY_TEST_CHROMIUM to an executable Chromium binary for the browser test. Inspect skips.

~~~sh
python -m pytest -q -rs tests/test_release_gate.py tests/test_reliability_integration.py tests/test_domain_verification.py tests/test_handoff_authority.py
python -m benchmarks.reliability_personas --seed 2027 --rounds 100
~~~

In 100 generated cases per schema, the deliberately incomplete smoke checks stayed green. All 300 prior signoffs became invalid after a recorded change. All 300 corrected candidates passed. All 300 hidden changes escaped when the approved source stayed unchanged. These repeated templates measure behavior under injection. They cannot establish field reliability or a lead over another product.

To roll back, pause promotions, reconcile any in-flight result, discard review sessions and restore the previous trusted build. In a clean checkout with only the patch applied, run `git apply -R --check /path/to/Entroly-reliability.patch` before `git apply -R /path/to/Entroly-reliability.patch`. Keep manual approval in place until the host policy is restored.

## Optional single-pass contract verification

When all CONTRACT pairs refer to one immutable local contract and artifact, use a single full verification per phase. This replaces repeated execution of the same oracle for each rule. The verifier still evaluates every rule, issues a separate observation for each challenge and repeats the entire process before the host commit. No cache survives between these evaluations. Keep app_factory unset and supply a fresh VerificationSession bound to the host-approved snapshot on each call.

~~~python
from entroly.release_gate import ReleaseGate
from examples.reliability_host import contract_batch

gate = ReleaseGate(approval, current, non_contract_probes,
                   contract_batch=contract_batch(session_for))
~~~

Supply every non-contract pair and no CONTRACT pairs in non_contract_probes. The approved CONTRACT rule IDs must match the entire contract. The host must authenticate the mapping of references to immutable approved bytes. Batch evidence still requires host-side reads. Keep content and file verification within the authorized host. This option changes the order of checks, so use only independent, read-only checks. For multiple artifacts, side effects or app probes, retain individual probes. To roll back this option, start a fresh gate with the original per-rule probes and omit contract_batch.

Run `python -m benchmarks.release_latency` from the source tree. Each row gives the median and p95 in milliseconds over 100 paired runs after warm-up, using synthetic shipping rules, local files and a simulated commit. Total includes final review and commit. Session creation, task start, handoff and verification timings are nested within these phases. No language model, external tracker or deployment is timed.

## Automatic completion checks

The Claude Code and Codex plugin bundles register Stop. The Gemini CLI extension registers AfterAgent. These notices are opt-in. The host must enable hooks and install this version of the Python package in a trusted environment with Node and python3 (python on Windows) on PATH. Use the packaged release, since isolated Python ignores the checkout and PYTHONPATH. Keep the executable search path outside the agent's control.

Configure the following once in the trusted environment in which you launch the agent. Use a dedicated environment for each project. Do not let an agent set its own approval paths.

~~~sh
export ENTROLY_SOURCE=/work/checkout
export ENTROLY_VERIFICATION_CONTRACT=/trusted/approved.json
export ENTROLY_VERIFICATION_ARTIFACT=checkout.json
export ENTROLY_VERIFICATION_EVIDENCE=/trusted/requirements.txt
export ENTROLY_VERIFY_ON_STOP=1
~~~

For a plain structured contract without byte evidence, omit ENTROLY_VERIFICATION_EVIDENCE. Setting only the activation flag cannot produce a pass. The completion launcher ignores stdin, checks the working directory, starts a fresh local verifier with package fetching disabled by design, and emits a fixed message with counts on a decisive outcome. It never asks the agent to retry or deploy. Unavailable checks require investigation. A silent or disabled hook is never authorization. Enforce the separate release check with externally pinned values on the actual release candidate.

The standard Python MCP server also recognizes the verification paths and exposes verify_handoff under its normal authorization rules. The completion command itself does not launch MCP. General plugin features can have different content access. Use an isolated host service and the opaque release protocol when Entroly must never access source content.

## Protect an exception even when compression would omit it

Consider an ordinary purchase that may receive a discount and a gift card that may not. The authorized owner maps the two passages to executable rules. This example creates a small fixture in an **empty protected test directory**. In production, use an independent approval process. Never mint approvals from the candidate.

~~~python
from hashlib import sha256
import json
from pathlib import Path

lines = [b"Gift cards are excluded.", b"Ordinary purchases qualify."]
source = b"\n".join(lines)
def digest(data):
    return "sha256:" + sha256(data).hexdigest()

rules, evidence = [], {}
for i, (resource, sentence) in enumerate(zip(["gift_card", "ordinary"], lines), 1):
    key = f"R{i}"
    start = source.index(sentence)
    rules.append(dict(id=key, role="buyer", resource=resource,
                      allow=[] if i == 1 else ["discount"]))
    evidence[key] = dict(byte_start=start, byte_end=start + len(sentence),
                         source_sha256=digest(source), fragment_sha256=digest(sentence))

contract = dict(schema="rbac.v1", revision=1, approved=True, roles=["buyer"],
                resources=["gift_card", "ordinary"], actions=["discount"],
                rules=rules, evidence=evidence)
Path("requirements.txt").write_bytes(source)
Path("approved.json").write_text(json.dumps(contract), encoding="utf-8")
~~~

The expected workspace artifact is `{"buyer":{"gift_card":[],"ordinary":["discount"]}}`. Granting the first discount must block even if tests for ordinary purchases pass. Run the earlier release command with the additional argument `--evidence-source /trusted/requirements.txt`. The approved contract digest covers the evidence map. The source document and contract must both be outside the writable root. Each file is limited to 65,536 bytes. Every approved rule must map to one nonempty UTF-8 byte range with an exclusive end. Existing exact-byte receipts provide these four fields. Reject normalized-text fingerprints. A change anywhere in the source requires renewed approval and an updated contract revision.

An authorized context builder can call the following before passing a working copy to an agent.

~~~python
from entroly.requirement_evidence import compress_approved_source

view = compress_approved_source(Path("approved.json").read_bytes(),
                                Path("requirements.txt").read_bytes(),
                                query="review checkout", budget_tokens=256)
~~~

The working copy keeps mandatory passages even if they exceed the requested budget. If formatting would change required text, the helper can return the original. Callers must respect provider input limits and stop instead of truncating protected content. No recovery bundle is created. Keep originals at their authorized source. This helper does not intercept prompts or rewrite provider messages automatically.

Each verification receipt reports mandatory and verified rule counts and whether source bytes were bound. Coverage refers to the approved executable contract only. Byte equality establishes integrity. The owner still has to validate the mapping from prose to rules, and unrecorded decisions remain invisible. Full approval checks run again before release. For minimal CLI output use `--summary`. Unset ENTROLY_VERIFY_ON_STOP to disable completion notices, keeping the independent release policy in force.
