# Strict privacy remediation and source inventory

This is a staged removal, not a configuration switch or zero-retention
certification. Product health telemetry, event capture, consent/pseudonym
management, uninstall survey, collector implementation/deployment, public
community polling and both OpenTelemetry exporters are removed from source.
Public registry downloads may still be queried by a developer tooling script;
they are not Entroly customer runtime observations.

Run from a full checkout:

```sh
python scripts/audit_privacy_sources.py --summary
python scripts/audit_privacy_sources.py > privacy-source-inventory.json
```

The scan enumerates tracked Python and Rust source, walks every line, reports
source locations for candidate network, persistence, collection, logging,
process/FFI boundaries, and checks Python parse status. It does not read runtime
files or collect customer data. It cannot establish reachability, indirect
calls, native dependency behavior, transitive SDK exports, or absence of data
retention. Treat the inventory as the queue for line-by-line semantic review,
not the review itself. A separate CI job runs it on the exact PR checkout.

## Operator-side computation is not project-side collection

Python SDK compression and message compression no longer call the automatic
savings tracker. Synthetic regression tests check that these entry points do
not access the tracker or create entries under the isolated Entroly directory.
This removes an unnecessary accounting side effect; it does not remove the
computation on inputs required for compression. No claim about actual
installations, customers, or historical data is inferred from source.

## Remaining blockers to strict zero retention

- Existing local value and optimization ledgers, activity logs, feedback and RAVS journals,
  source indexes, vaults, checkpoints, exact recovery stores and receipts may
  retain user data. Rework or remove each persistent path; do not conflate a
  retention pruner with a data producer (Rust telemetry.rs currently prunes
  local JSONL).
- Notifications and external verification can transmit data. Review Python and WASM paths.
  The former Python and JavaScript federation implementation, transport and activation surfaces have been removed.
- Provider traffic is the operator's authorized model traffic, not Entroly
  analytics; a provider's retention policy is outside Entroly's control.
- Local and configured metrics endpoints are not the removed OTEL exporters.
  Their retention/scraping and dashboard behavior require separate review.
- Historical artifacts, previously deployed collectors, existing data and old
  installed releases are not deleted by a source-code PR.
- JavaScript/WASM bindings, deployment configuration, package dependencies and
  real runtime network/filesystem canary tests are also required before any
  product-wide claim.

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
