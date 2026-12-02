# 1.0.93 runtime release notes

Published on 2026-12-02 from validated source `8ee805aafef0e93fe5f3382a28fbe69442cbdb7a`.

[Release and platform archives](https://github.com/juyterman1000/entroly/releases/tag/entroly-v1.0.93). Python, native wheels, npm packages and the container are published.

## Changes

- Shared agent allocations reserve mandatory minimums before distributing
  surplus. Feasible allocations stay within the total token cap; impossible
  minimums and invalid priorities fail instead of returning oversized quotas.
  Python, native and WASM interfaces use the checked allocation boundary.
- Subagent spawning reserves sibling capacity atomically within a coordinator,
  uses the parent's quota for nested workers, and cleans up descendant quotas
  and subscriptions on despawn. Failed context selection leaves no child.
- The native wheel exports the existing `MemoryManager`. MemoryFabric retains
  MemoryOS as its public recall and safety boundary and refuses stale native
  kernels. This is not a change to the default public recall backend.
- `entroly capabilities` reports Work Graph, native memory and messaging
  bindings independently; `entroly doctor` checks Work Graph separately.
- Includes host-specific activation diagnostics, optional provider-usage
  metrics and the opt-in Responses instruction-cache workaround merged since
  1.0.92. See their linked guides in the README for activation and limits.
- Desktop displays unknown receipt/security/health results as unavailable,
  removes fixed savings projections and receipt fixtures, and marks architecture
  and heuristic views as references. Clipboard exports are unsigned status
  snapshots rather than fabricated verification or compliance certificates.
  Disconnects clear previously observed numbers, and mobile status controls fit
  the viewport.

## Upgrade and verify

```bash
python -m pip install --upgrade 'entroly[core]==1.0.93'
entroly doctor --json
entroly capabilities --json
entroly activation status --host codex --json
```

No stored-state migration is required. Callers relying on oversized allocations
must handle `ValueError` (Python/native), rejection (WASM), or the checked Rust
result. The legacy Rust `allocate` API returns an error object for invalid plans.
To roll back package behavior, reinstall the previously verified 1.0.92 packages;
avoid mixing Python and native package versions.

## Evidence and limits

Local validation covers quota bounds under skewed priorities, infeasible minima,
concurrent and nested spawning, failed-selection cleanup, native agent-scoped
memory recall, and independent capability gates. The shared engine suite passed
682 tests with one ignored; native Rust passed 138 with 11 ignored; 346 selected
Python tests passed. Native wheel and WASM release builds succeeded. Built Python
wheel/source and native-wheel metadata passed validation; an installed-wheel
doctor reported healthy with the expected warning for a stopped local proxy.
The compiled WASM artifact passed 45 Node end-to-end checks, including the
allocation grid and invalid-plan rejection, plus the cross-runtime receipt,
recovery-handle, memory-record and continuation golden vectors.
The reviewed head passed 68 hosted checks (five skipped); all post-merge
validation workflows passed before coordinated publication.

No new network calls, provider credentials, hosted service, telemetry exporter,
or automatic agent launch is enabled by these changes. Local quota reservations
are not distributed spend enforcement. Host labels are not authenticated vendor
identities. These tests do not establish live interrupted-session recovery,
task-quality preservation, lower provider bills or competitive leadership.

The dashboard recording covers offline unavailable values, an empty receipt
view, the unsigned-status modal and mobile layout. Browser checks also exercise
a mocked stats response followed by a disconnect; neither is live-provider
evidence. The UI and release-focused regression selection passed 65 tests.

See [runtime contracts](multiagent-runtime-contracts.md) for the exact boundary.

The Windows archive imports `VCRUNTIME140.dll` and requires the Microsoft
Visual C++ v14 x64 runtime. The Scoop manifest documents this prerequisite.
