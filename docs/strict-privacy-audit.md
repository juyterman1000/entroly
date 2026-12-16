# Strict privacy remediation and source inventory

This is a staged removal, not a configuration switch or zero-retention
certification. Product health telemetry, event capture, consent/pseudonym
management, uninstall survey, collector implementation/deployment, public
community polling and both OpenTelemetry exporters are removed from source.
Public registry downloads may still be queried by a developer tooling script;
they are not runtime input observations.

Run from a full checkout:

```sh
python scripts/audit_privacy_sources.py --summary
python scripts/audit_privacy_sources.py > privacy-source-inventory.json
```

The scan enumerates **all Git-tracked files**, walks every UTF-8 text line (including Python, Rust, JavaScript, TypeScript, Java, Kotlin, shell, PowerShell, Ruby, Go, HTML, notebooks, manifests and deployment configuration), reports
source locations for candidate network, persistence, collection, logging,
process/FFI boundaries, and checks Python parse status. It does not read runtime
files or collect runtime input data. It cannot establish reachability, indirect
calls, native dependency behavior, transitive SDK exports, or absence of data
retention. Treat the inventory as the queue for line-by-line semantic review,
not the review itself. A separate CI job runs it on the exact PR checkout. Binary/non-UTF-8 files are explicitly inventoried, not silently ignored.

## Operator-side computation is not project-side collection

Python SDK compression and message compression no longer call the automatic
savings tracker. Synthetic regression tests check that these entry points do
not access the tracker or create entries under the isolated Entroly directory.
This removes an unnecessary accounting side effect; it does not remove the
computation on inputs required for compression. No claim about actual installations or historical data is inferred from source.

## Remaining blockers to strict zero retention

- Existing local value and optimization ledgers, activity logs, feedback and RAVS journals,
  source indexes, vaults, checkpoints, exact recovery stores and receipts may
  retain runtime input data. Rework or remove each persistent path; do not conflate a
  retention pruner with a data producer (Rust telemetry.rs currently prunes
  local JSONL).
- External verification can transmit data and remains under review. Python and
  JavaScript notification gateways and the durable event-delivery queue have
  been physically removed. Historical queue files are neither read nor deleted.
  The former Python and JavaScript federation implementation, transport and activation surfaces have been removed.
- Provider forwarding is outside the strict local-computation target and must
  be removed. A provider's retention policy is outside Entroly's control.
- Local and configured metrics endpoints are not the removed OTEL exporters.
  Their retention/scraping and dashboard behavior require separate review.
- Historical artifacts, previously deployed collectors, existing data and old
  installed releases are not deleted by a source-code PR.
- JavaScript/WASM bindings, deployment configuration, package dependencies and
  real runtime network/filesystem canary tests are also required before any
  project-wide claim.

The stateless reasoning governor is a separate PR. It never needs these
analytics services. Integrate only through a content-free, caller-owned
interface, not through the existing persistent ledgers.

The standalone Rust forwarding server, its CLI subcommand, feature and HTTP
client/server dependencies have been removed. The local compression binary
remains. The SQLite usage ledger and its query/export command are also removed; pure
provider-usage normalization and price calculation remain. No persisted request
records are used for reconciliation, replay deduplication, or streaming receipt
fallback. The remaining Python proxy must not advertise those guarantees.
The Python provider proxy and persistent data paths still require
separate removal; this is not an end-to-end zero-retention certification.

The optimization SQLite ledger, its constructor and event replay/adjustment hooks
have also been deleted. The health dashboard no longer reads the historical
optimization database. Caller-supplied numeric accounting can still be calculated
without a store; absent evidence is unavailable. Recovery store files and the
remaining memory/vault/checkpoint paths are still present and are not certified.

MemoryOS and MemoryFabric file save/load implementations, the standalone durable
memory CLI, and TaskDreamer's durable outcome-memory recording have been
removed. The communication adapter no longer opens or writes a MemoryOS file.
In-process memory, task capsules, native long-term memory, separate communication
stores and other state paths are not covered by this removal.

## Fail-closed semantic review gate

Run `python scripts/audit_privacy_sources.py --summary --require-reviewed`.
Every tracked file (except the schema-validated review manifest itself) requires
an exact SHA-256, full-file review attestation, reviewer, disposition and data-flow
rationale. Each flagged line/category requires its own reviewed disposition and
rationale; binary and non-UTF-8 files require additional review evidence.
Changed files invalidate their previous reviews. No blanket approvals are generated.
The initial manifest is empty: **the gate intentionally fails until actual review
is completed**. Passing the gate would establish review-attestation completeness,
not proof of no retention or transmission. Runtime canary tests and independent
review of dependency/binary behavior are still necessary. No claim of 100% privacy
is made by the tool, even with complete attestations.

The JavaScript/WASM CLI and MCP server no longer load or write the legacy
compressed engine index or checkpoint files, including at shutdown. The
checkpoint module and its package exports are removed. This does not remove
separate activation caches, feedback journals, vaults, Work Graph stores,
or Python checkpoint paths; those remain blockers. Old files are not read
or automatically deleted by this removal.

The JavaScript/WASM automatic feedback journal, on-disk configuration updates,
background autotuning and cross-session query/source capture have been removed.
Reward-weighted regression, exploration and task priors are available as local
functions with explicit ordered numeric samples; no learned profile is retained
by those functions. The former background dreaming loop is replaced by a pure
caller-invoked numerical cycle. Other runtime state, including Python learning
paths, remains subject to review.

Node/WASM activation now builds a fresh in-process index per invocation. Its
lock files, persistent cache, index metadata, activation receipts and prompt/
session fingerprints have been removed. Status explicitly reports unobserved,
not a fabricated active history. Existing state files are ignored. Project
source indexing remains a local read path; Python activation and other runtime
stores remain blockers.

The Python checkpoint manager's disk reads, writes, file locks, identity generation,
peer merging and retention scans are removed. Legacy checkpoint entry points fail
closed or return no historical records; the MCP checkpoint/resume tools and shutdown
checkpoint write are removed. Python engine warm-start index I/O is removed even
when an old configuration requests it. Reconciliation duplicate/freshness metadata
is now scoped to the live engine object, not persisted, and does not cross instances.
The engine no longer initializes long-term memory automatically. This does not
remove separate recovery stores, explicit native persistence APIs, or other Python
integration storage. Per-engine transient state still needs lifecycle isolation testing.

The primary Python reverse-proxy request handlers and provider forwarding
implementation were removed. The old app factory and class reject construction;
CLI/container proxy startup and daemon worker entry paths cannot start them.
The live interceptor no longer installs import-time transport patches. The optional
PyPI update checker and its cache were removed. Independent legacy transport
adapters and provider integrations remain audit blockers; do not certify zero egress.

Python activation no longer creates cache locks, prompt/session fingerprints,
turn claims, receipts, lifecycle records or history reads. Fresh selection uses
an isolated live engine and a per-call file cap, without modifying environment
variables. Explicit hook-install configuration changes are separate. Auto-index
no longer launches automatic belief seeding or reads the old vault for attached
beliefs. Git discovery's temporary output capture and other index/runtime paths
remain subject to the all-language audit; this is not a no-I/O certification.

Python and JavaScript runtime value-tracking storage, historical activity reads,
recording, lock files, automatic pricing-file lookup and singleton state are
removed from the tracker implementations. The compatibility API explicitly
reports measurement unavailable and refuses to fund external evolution. Static
pricing arithmetic remains, using only bundled rates. Old tracking files are
not accessed or automatically deleted. Other attribution/receipt and native
accounting surfaces still require review.

Retired Python and JavaScript vault manager storage, Python belief ledger and historical hygiene scan, JavaScript vault observer, and durable Python/JavaScript Work Graph adapters. Their public compatibility operations return an explicit removed status or refuse historical operations. The underlying graph engine and explicit belief formatting and hash helpers are retained. Independent consumers which read files or maintain separate skill/receipt state still require audit. Legacy historical files are not read or deleted by the retired adapters.

Removed the Python historical CCR singleton and all three compression retrieval storage implementations. Retired implicit receipt/index artifact I/O, persisted recovery bundle writes/reads and session tool-event journal writes/reads. Explicit input-to-output receipt computation and exact digest comparison remain available; callers must supply their own evidence again. Old handles cannot promise historical replay. Other native recovery APIs and direct-file consumers remain subject to audit.

Retired the legacy Python bounded HTTP clients, catch-all forwarding handler, remote proxy app middleware, and Copilot credential acquisition/forwarding adapter. Removed import-time transport patching from those modules. Numerical retry/circuit-breaker helpers remain explicit local computation. Other gateway/traffic observation and provider integration modules are still audit blockers; no claim of repository-wide network isolation is made.

Retired Python/Node historical Work Graph context snapshot storage, legacy gateway/routing observers, request/receipt attribution globals, live traffic value tracking and automatic projection hooks. Explicit numeric value aggregation, receipt hash verification and native exact-byte snapshot verification remain available. Retired paths cannot write history or patch live provider forwarding. Separate direct provider, background processing, native and integration paths remain unverified.

The source inventory now separately enumerates dependency/build manifests, lockfiles and binary/encoding inputs with SHA-256 fingerprints. Attesting those inputs requires structured evidence references and report digests. This validates coverage and evidence format, not report authenticity or semantic correctness. Resolved dependency closure, generated release binaries and runtime behavior remain uncertified. The semantic manifest remains unfilled rather than fabricating reviews. Added a CI job for synthetic Node storage retirement regression tests.
