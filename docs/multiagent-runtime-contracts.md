# Multi-agent runtime contracts

Version 1.0.93 connects existing budget, coordination, memory and diagnostic
surfaces without requiring every tool or memory backend to be active.

## Budget invariants

`NkbeAllocator` retains the existing utility heuristic. It reserves mandatory
minimums before apportioning discretionary tokens, using integer largest
remainders with deterministic name ordering. Scaling whole quotas and then
reapplying minimums could exceed the cap: a 4,096-token plan with minimums
1,024 and weights 10/0.1 previously returned 5,078 tokens in the Python path.
The corrected allocation stays within 4,096. This measures a local planning
invariant, not a provider bill or task-quality result.

- Feasible plans respect every minimum and the global token bound.
- Infeasible minimums raise `ValueError` in Python/PyO3 and reject the WASM
  `allocateJSON` call. The shared Rust `try_allocate` returns an error; its
  compatibility `allocate` method returns an error object instead of quotas.
- Agent names are unique. Registering a name again replaces its prior entry.
- Nonfinite or nonpositive priorities are refused.
- Zero minimums remain zero instead of becoming the default minimum.

`CodingHarnessBudgetController` remains the API for reserving primary context,
stable prefixes and retrieval capacity before planning subagent quotas, with
an optional caller-priced spend ceiling. Planning costs are not actual usage.

`SubagentOrchestrator` reserves sibling quotas within their parent's capacity.
Nested workers use the parent's assigned quota. The 1,024-token child floor
cannot exceed remaining capacity; that spawn returns `None` instead.
Reservations, tree registration and inbox creation commit only after context
selection succeeds. Spawn/despawn operations are serialized within one
coordinator. Despawning a worker releases its descendants and subscriptions.

These helpers plan local context. They do not launch every vendor's agent,
meter all future calls, enforce filesystem permissions, or synchronize quota
reservations between coordinator processes. Use host controls and the durable
Work Graph where those boundaries are required.

## Inspect existing capabilities

```bash
entroly capabilities --json
entroly doctor --json
entroly activation status --host codex --json
```

The capability report checks Work Graph, native memory and messaging symbols
separately from context-selection health. It reports missing/stale bindings
without filesystem paths or raw import errors. `doctor` includes the distinct
Work Graph check. Capability availability does not establish that a host hook
ran; use the host-specific activation receipt for that observation.

The native wheel exports the existing `MemoryManager` API. MemoryFabric's
public MemoryOS path and its safety policy remain the public recall boundary;
the low-level manager is an optional native interface. See [memory layers and
their limits](memory-fabric.md).

## Evidence and remaining live validation

The budget grid, failed selections, concurrent spawns, nested cleanup, native
memory round trip and capability gates have local regression tests. Shared
Rust tests cover allocation bounds, infeasible plans and large minimum sums.
The native and WASM bindings delegate to the checked shared allocator.

The repository already contains `benchmarks.cross_agent_cli` and
`benchmarks.cross_agent_matched` for bounded, supplied-context CLI trials.
They require actual configured accounts for live calls and do not measure
autonomous interrupted agent-to-agent sessions. Local handoff evidence tests
also remain distinct from live vendor sessions. Neither test counts nor tool
registration counts establish lower bills, preserved task quality or
competitive leadership. Those require frozen paired live tasks, independent
completion checks and complete provider usage/cost records.
