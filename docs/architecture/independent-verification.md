# Independent verification preview

Independent verification checks a repository JSON artifact against a separate,
host-approved contract stored outside the agent's writable directory, without
executing submitted code, trusting agent test claims, or calling a model. Three
finite/piecewise-complete contract schemas are supported:

- `shipping.v1`: piecewise-constant region shipping fees and free-shipping
  thresholds (`threshold`, `below`, `endpoints`, `transitions`), plus optional
  WSGI `GET /quote?region=..&subtotal=..` probes.
- `rbac.v1`: exhaustive finite `roles x resources x actions` access-control
  matrices (`grants`, `escalation`, `cross_resource`, `default_deny`), plus
  optional WSGI `GET /check?role=..&resource=..&action=..` probes.
- `state_machine.v1`: exhaustive finite `states x events` lifecycle transitions
  and terminal-state locks (`valid_transitions`, `terminal_locks`,
  `forbidden_shortcuts`, `illegal_events`), plus optional WSGI
  `GET /step?state=..&event=..` probes.

Other business rules require a separate oracle. See [cross-agent review and release](reliability-release.md)
for optional host-side tracker readers and web, mobile, API and database checks.

## Try it locally

Use a trusted installation of this checkout with MCP dependencies. Start in a
disposable project directory. Keep the approved contract **outside** that
directory in a location the implementing agent cannot modify. The host must
enforce permissions and provenance. An approval field alone proves neither.
Use plain UTF-8 without a byte order mark.

Save the following as `../approved.json`.

```json
{
  "schema": "shipping.v1",
  "revision": 1,
  "approved": true,
  "rules": [{"id": "R7", "region": "US", "free_from": 5000, "fee": 399}]
}
```

Save the following as `shipping.json` inside the project.

```json
{"US": [[0, 399], [987, 111], [988, 399], [5000, 0]]}
```

Each pair gives the inclusive start and the fee, both in cents. The last
applicable start wins. This table charges 111 cents at exactly 987 cents.
Checking only the free shipping threshold would miss the defect.

```sh
python -I -B -m entroly.independent_verification check --contract ../approved.json --artifact shipping.json --show-witness
```

The expected result is `block` with an expected fee of 399 and a tariff fee
of 111. Replace the table with `{"US":[[0,399],[5000,0]]}` and rerun.
Expect `accept_within_scope`. Omit `--show-witness` to withhold monetary
amounts. Use absolute paths if the launcher normalizes relative paths differently.

| CLI exit | Meaning |
| --- | --- |
| 0 | The exact tariff met every supported rule. |
| 1 | A violation was found. |
| 2 | Verification was unavailable or incomplete. |

CI should run a fresh `check` against the actual artifact in an immutable
staging area. Allow only exit 0 with a valid result and recheck exact contract
and artifact digests before consumption. Treat any missing result or other
exit as a hold. There is no deployment authority, automatic interception,
external timestamp or release signature here.

## MCP

To run only this tool, launch the following as a **private stdio** server
with the project as its working directory. This entry point skips Entroly's
indexing and other MCP tools. See [closed RSI modes](closed-rsi-modes.md) for serving and research controls.

```sh
python -I -B -m entroly.independent_verification stdio --contract ../approved.json --artifact shipping.json
```

The host can instead call
`create_mcp_server(verification=VerificationConfig(contract, artifact))`
using `Path` objects and the matching Entroly project root. The optional
`verify_handoff` tool is available in both public and full profiles with this
configuration. Explicit tool allowlists still apply. Do not share an instance
between customers or expose it on a network. Other server features keep their
existing data retention behavior.

| Action | Behavior |
| --- | --- |
| `begin_task` | Load the authorized revision and return requirement IDs. |
| `sync_requirements` | Compare IDs and approved fields. A changed contract requires a higher revision and a new handoff. |
| `handoff` | Bind the current local artifact bytes. This is required again after edits. |
| `verify`, `reverify` | Execute checks and return a receipt. Both inputs are rechecked after execution. |
| `explain_decision` | Use `receipt_id` to read the latest current decision and findings. |
| `signoff` | Require the latest server-held receipt ID and revalidate inputs. API acceptance also requires a fresh execution which returns a new receipt. |
| `report_escape` | For a passing API receipt, supply `receipt_id`, `rule_id` and a suspected `subtotal` in cents. A reproduced mismatch revokes the receipt and adds a mandatory probe. |

Only the host selects files, execution adapters and disclosure. The tool
accepts no verdict, command, URL, uploaded test output or arbitrary rule.
An escalation clears the active handoff. After resolving it, sync and hand
off again. Revisions must increase within the session. Restarting loses
revision history, regression probes and learning. Put permanent regression
cases and authoritative revisions in the customer's own test system.

## Evidence boundary

- Each file is limited to 64 KiB. Up to 16 rules use distinct uppercase
  two-letter regions and IDs of the form R1 to R999999. Each region has
  1-32 strictly increasing tier starts beginning at zero. Amounts are
  integer cents from 0 to 100,000,000. Approved fees and thresholds are
  positive. Unknown fields, duplicate keys, invalid types and unavailable
  inputs cannot yield acceptance.
- On this domain the tariff and oracle are constant between consecutive
  starts in the union of their boundaries. Checking zero and every start
  therefore covers the whole domain. Both missing and unexpected regions
  block acceptance. No such completeness claim applies to web behavior.
- For an API, pass `app_factory` and a distinct versioned `environment` in
  `VerificationConfig` from `entroly.independent_verification`. The factory
  receives exact tariff bytes and supplies a fresh trusted WSGI application
  per probe. It handles `GET /quote?region=US&subtotal=987`, returning
  `200 OK` with a JSON body such as `{"fee":399}`. A mismatch must repeat.
  Use a deterministic test double for external dependencies. No sockets are
  opened by this adapter. The host controls code isolation, environment
  identity, timeouts and network restrictions. Python callbacks are trusted
  code and must never load agent-provided modules, call models or access
  production. Receipt scope covers the tariff and sampled API observations
  under that host assertion, not a deployed service build.
- At most 16 confirmed additional subtotal probes are retained in memory.
  A further distinct escape exhausts the session and requires investigation.
  The report identifies the reproduced violation. It cannot establish why
  the original test suite missed it.
- Keep the contract and artifact directories stable during checks. Avoid
  links, redirected paths and concurrent writers. Hash checks alone cannot
  protect against a hostile filesystem or prove who approved a file.
- Receipts include rule IDs, status, source and evidence digests, the
  effective probe order and a random session receipt handle. These are
  sensitive metadata. Keep the client and its logs private. No raw source,
  prompts or general test logs are stored by this verifier. A receipt is
  scoped evidence, not a signature or an assurance of defect-free software.

## Closed learning

Adaptive is the default. Observe evaluates four bounded orders without changing the fixed sequence.
Adaptive can move one of four mandatory probe families to the front.
Research checks all 24 permutations in shadow. Every family still runs. Its outcome is the number of probes through
the first counterexample. It uses verified failure bits already collected,
with no extra inference or verification runs for learning. Different wrong
fees at the same earliest failing rule and amount count only once.
An eight-case screen freezes one challenger. Eight later distinct failures
compare it with the incumbent and fixed order using a second cost calculation.
Promotion requires at least six strict wins against both controls, no loss
and no regression on protected examples. A slower live result than the
fixed order triggers rollback and quarantine. The session trains on up to
128 distinct failure patterns. A new contract or confirmed escape changes
the probe problem and resets the scheduling trial.

This is a bounded empirical check on potentially correlated edits. It
does not establish statistical independence, fewer total checks, faster
completion or a higher defect detection rate. Use a fixed-order comparison
on new applications before making performance claims.

Run `python -m pytest tests/test_independent_verification.py -q` for the
CLI, MCP, closed-learning, privacy and interval tests. Remove the host
configuration or stop the dedicated server to disable the preview.
