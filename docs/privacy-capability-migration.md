# Privacy capability migration: release gate, not certification

## Scope

The standalone numerical Rust core accepts only bounded scalars and request-local
ordinals. The legacy Python and Node distribution does not yet meet that
boundary. No user-data collection, owned storage, proxy interception, provider
credentials or telemetry may be reintroduced to obtain feature parity.
Caller-side feature extraction and source recovery are distinct from the core.
Numeric observations themselves may be sensitive and must remain caller-owned.

## Initial capability inventory

| Capability | Existing surface | Strict destination | Evidence still needed |
|---|---|---|---|
| Token accounting | tokens.py, usage_ledger.py | host token counts, numeric accounting | provider parity |
| Compression | evidence_locked_compression.py, shell_codec.py, qccr.rs | required-evidence planner, host renderer | quality, full overhead, real tasks |
| Semantic retrieval | neural_evidence_selector.py, bm25.rs, depgraph.rs | host score extraction and numerical ranking | recall, latency, integration |
| Large files/logs | auto_index.py, shell_hook.py | caller numeric windows and streaming rank | end-to-end streaming parser belongs to host |
| Caching | cache.rs, read_delivery_cache.py, cache_aligner.py | host-owned cache with eligibility predicate | stale and cross-agent runtime tests |
| Hygiene | vault_hygiene.py, semantic_dedup.rs | numerical overlap/verified flags | parity and host integration |
| MCP overhead | mcp_response.py, tool_schema_deferral.py | host tool shaping, no owned recovery | full-wire cost and task tests |
| Recovery | ccr.py, compression_retrieval_store.py | host-owned original and authenticated version; finite decision certificates | no arbitrary erased-data recovery |
| Adaptation | learning.rs, reasoning_governor.py, online_learner.py | stateless numeric observations and robust decisions | policy parity |
| Multi-agent | nkbe.rs, work_graph.rs | numeric resource allocation | host boundaries, contention tests |
| Verification | witness.py, receipt_merkle.py | host-authenticated evidence, mathematical decisions | formal review and correctness tests |
| Privacy | all runtimes and packages | isolated dependency-free core | full audit, release integrity, isolation |

This is a starting capability map, not an exhaustive registry. File presence
does not establish reachability, mathematical novelty, or functional parity.

## New migration increment

- Streaming rank accepts bounded numeric windows and returns caller-owned
  summaries. Ordering is required flag, score, then ordinal. Infeasible
  mandatory cardinality returns no selection. The exact top-k invariant
  follows by induction: an item outside the old top-k cannot enter the new
  top-k merely because new items were added. This is not a token knapsack,
  semantic parser, or an end-to-end huge-file benchmark.
- Legacy neural recovery can validate caller-supplied source ranges and return
  caller-owned descriptors. No store is restored. Trusted descriptor and source
  version are host assumptions. Old disk recovery tests are replaced with
  explicit retirement, offset, complete receipt, tamper and no-I/O tests.
  This adapter processes raw content and is not part of the strict core.
- Node canary explicitly disables libuv io_uring via UV_USE_IO_URING=0; the
  trace parser still rejects all observed io_uring calls. A passing scoped
  canary would not establish the default runtime's privacy. Production host
  sandbox and default-runtime coverage remain separate release blockers.

## Release gates (all mandatory, none waived)

1. All-language semantic source review and resolved dependency/binary review.
2. No unauthorized filesystem or network operation; trace positive controls,
   no uninspected async I/O, OS enforcement for the release target.
3. Isolated mathematical artifact, authenticated distribution and reproducible builds.
4. Feature registry with independently validated host integrations and
   preserved mathematical capabilities; no silent retirement of task behavior.
5. Baseline-matched task quality, total token/cost accounting, latency, memory,
   cache correctness and recovery assumptions on public/synthetic workloads.
6. Independent security review; document host/provider and side-channel limits.

The current draft is not a privacy certification. Do not mark the review
manifest complete without actual SHA-bound review. No test results are implied
by adding tests, and no gate should be removed to make a merge green.

## Resource and cache migration increment

The strict numerical Rust core now implements exact discrete max-min allocation of residual resources after mandatory minima and exact modeled-cost selection over host-verified feasible plans. It counts disjoint billing classes without double-counting reasoning. The proof of residual water filling follows from progressive filling: at the maximal common integer level, each unsaturated demand can receive at most one additional unit before a higher common level becomes feasible. Equal remainders use ordinal order. These calculations assume the caller's counts, quality evidence and price units are valid; they do not establish provider savings or task correctness.

The legacy PAC-KV cache aligner no longer owns client keys, raw prompts, hashes, prior receipts or cumulative statistics. Callers must independently verify warmth for each call. Existing callers without that evidence take the cold path; automatic cross-turn savings are not claimed. The PAC-KV adapter still processes raw content transiently and does not belong to the strict core. Other legacy cache surfaces, including MCP read-delivery session state and KV lease tracking, remain open privacy blockers. The previous restricted Node canary still encountered six uninspected io_uring syscalls; the trace gate is not waived.
