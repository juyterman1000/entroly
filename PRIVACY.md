# Privacy boundaries (research project)

## Local execution versus data collection

Entroly is a learning and research software project. Its context optimization, indexing and
verification necessarily compute on inputs in the operator's environment.
That local computation is not a transfer to the Entroly project. The standalone
Python compression SDK no longer automatically records usage or savings in a
local tracker. It does not require an Entroly-hosted inference or analytics
service. Other runtime paths still have storage and configured network
boundaries, described below. The engineering target is transient local computation
without independent collection, persistence or transmission of input data.
That target is not yet established by source or runtime evidence.

Local indexing, context selection, and deterministic verification run on your
machine. The standalone Rust binary no longer has a provider forwarding server.
The Python provider proxy and explicitly enabled integrations can transmit
data. Product-health telemetry, surveys, and OpenTelemetry exporters have been
removed from this source revision, not merely switched off. Update checks and
runtime native-engine repair remain separate opt-in network operations.

One path is not off by default: `entroly serve` pulls a container image from
`ghcr.io` when the native engine is unusable and Docker is available. This is
the documented remedy for a missing engine, it announces the pull on standard
error, and `ENTROLY_NO_DOCKER=1` runs the installed engine instead. No other
subcommand reaches it — every other token routes to the local CLI, and a bare
`entroly` under an MCP host starts the local server directly.

The table below lists known recipients;
`scripts/check_egress_disclosure.py` fails the build if the runtime gains a
destination this policy does not name.

This policy describes this revision; older releases may differ.

## Network recipients and controls

| Feature | Recipient and data | Activation |
| --- | --- | --- |
| Cloud LLM proxy | Configured provider receives requests, including selected code, prompts, and tool data. Its data policy applies. | Operator configures and uses a provider route. |
| WITNESS NLI | OpenAI receives verification prompts, evidence, and extracted claims. | `--witness-nli` or `ENTROLY_WITNESS_NLI=1`, with credentials. |
| Native repair | Configured package index (normally PyPI) and package hosts receive installer requests. Entroly does not attach repository content. | Explicit `entroly.repair()` or startup opt-in `ENTROLY_ENABLE_SELF_HEAL=1`. |
| Container image | `ghcr.io` receives a pull request for the image matching the installed version. Entroly does not attach repository content. | **Not off by default.** `entroly serve` pulls when the native engine is unusable and Docker is available, or when `ENTROLY_DOCKER_IMAGE` asks for the container. `ENTROLY_NO_DOCKER=1` runs the installed engine instead. |

Package managers can honor custom indexes, mirrors, credentials, and proxies;
review their configuration before allowing installation. `ENTROLY_NO_SELF_HEAL=1`
and `ENTROLY_AIR_GAP=1` override explicit and automatic repair. Imports never
trigger repair. Without a usable native engine, affected selection paths report
degraded behavior and label budget-only reduction figures as unearned.

Local preprocessing does not prevent the proxy sending code to your provider.
Optional RAVS model substitution (`ENTROLY_RAVS_ROUTER=1`) stays within the original
provider on the live gateway path. See [provider boundaries](docs/gateway-provider-boundary.md).
Active escalation can repeat a request to the configured provider. Startup
provider probing requires `ENTROLY_CHECK_UPSTREAM=1`.

Feature flags are not an operating-system network sandbox. Strict offline
operation also requires network isolation and review of custom tools, provider
routes, package managers, and configured integrations.

## Removed analytics surfaces

This revision contains no product-health event producer, pseudonymous telemetry
queue, Python telemetry collector, uninstall survey, or OpenTelemetry value/usage
exporter. The former hosted collector deployment code is removed as well.
Federated weight sharing, its persisted client identity, contribution files,
and GitHub transport are removed from the Python and JavaScript implementations.
Existing files or historical GitHub contributions are not automatically deleted.
Older published packages may still contain these paths. Removing code does not
delete historical local queues, previously uploaded events, or a separately
deployed service. An operator must retire any existing collector deployment and
handle historical data according to its retention/deletion obligations.

This is not an end-to-end zero-retention certification. The separate local
aggregate accounting, recovery, logging, learning, and provider surfaces
described here remain subject to audit.

The former per-request SQLite usage ledger and its CLI query/export command
have been removed. Token parsing and per-call pricing remain local calculations;
existing proxy aggregates and other storage surfaces are not removed by this change.
The optimization SQLite ledger and its read/write integration have also been removed.
Historical ledger files are not opened or deleted automatically.

## Persistent reasoning governor

The standalone [reasoning governor SDK](docs/persistent-reasoning-governor.md)
accepts only caller-owned bounded token counters and boolean signals. It has
no collection, retention, network, logging, or telemetry path of its own. It is
not automatically enabled in the proxy or other integrations. This narrow
contract does not change the data handling of the other features below or of
any host/provider using the SDK.

## Local storage and recovery

State can include code, original prompts, paths, receipts, Context Commits,
vaults, logs, and recovery data. Locations depend on the surface, workspace,
explicit store path, and `ENTROLY_DIR`. Some defaults live under `~/.entroly/`;
checkpoint creation can fall back to an OS temporary directory. Deleting the
current project's `.entroly/` is not complete erasure.

Recovery data is **not encrypted by Entroly**. Exact recovery retains input;
a secret detector cannot guarantee that stored originals contain no secrets.
Keep artifacts as private as their source and inspect them before sharing.
See [recovery-data security](docs/recovery-data-security.md) for locations,
permissions, atomic writes, scope limitations, retention, and deletion.
Receipt and Context Commit retention is operator-managed.

## Tools and verification limits

Promoted `tool.py` skills execute only with `ENTROLY_EXECUTE_PROMOTED_SKILLS=1`.
They run in subprocesses with a timeout, which is not a security sandbox. Review
executable vault state and bound its filesystem and network permissions.

`entroly doctor --privacy` inspects selected source patterns and configuration.
It does not observe all network traffic, verify every integration, audit OS ACLs,
or certify that no data can leave the machine. Verification and secret-scanning
heuristics can miss cases; neither guarantees no hallucinations or full redaction.

## Contact

Use [SECURITY.md](SECURITY.md) for private vulnerability or sensitive privacy
reports. Use [GitHub Issues](https://github.com/juyterman1000/entroly/issues) for
non-sensitive questions. Never attach private code, credentials, or unredacted
recovery artifacts to a public report.

The Python and JavaScript notification gateways and durable event-delivery
queue have been removed. Existing notification databases are not replayed or
automatically deleted. Other network and storage paths remain under review.

The main Python provider-forwarding implementation, live compression installer,
proxy launcher and automatic update check have been retired. Direct provider
integration modules and legacy transport adapters still require review; the
remaining network-recipient table is not a zero-egress certification.
