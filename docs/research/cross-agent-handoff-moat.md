# Research direction for cross-agent handoffs

Entroly's strongest opportunity is to make work portable **with a decision
about which prior results still apply**. A successor gets the work state,
the authority to continue, and an explanation of which checks it can reuse
or must rerun. An open conformance suite and integrations that know how to
verify those decisions could make this capability harder to reproduce over
time. That is a product hypothesis to test with real teams.

This targeted November 2026 review covered arXiv, NeurIPS, ICLR, ICML, ICFP,
ICSE and USENIX. It focused on agent takeover, durable memory, incremental
verification, provenance and statistical risk. Recent arXiv results are
preprints. Research results below refer to the authors' workloads. The
implementation was checked against Entroly's remote `main` at `4463f8d`.

## What the research changes

| Research | Implication for Entroly |
| --- | --- |
| *Handoff Debt* (arXiv) found that passing predecessor context decreased median agent events by 20–59% and cumulative prompt tokens by 42–63% versus repository-only takeover across its three primary successor models. Solved-rate effects varied. | Measure cost and correctness together at matched interrupt points. Include raw traces and structured notes as serious baselines. [Paper](https://arxiv.org/html/2606.02875v2) |
| *MemTrace* (arXiv) stores trace-backed anchors and checks historical evidence against the evolving repository. *G-Memory* (NeurIPS) applies hierarchical memory to multiple agents. | State-aware memory and graph structure have close prior art. Test whether independent successor checks and scoped transfer of write authority add value beyond retrieval. [MemTrace](https://arxiv.org/html/2610.04838v3) · [G-Memory](https://proceedings.neurips.cc/paper_files/paper/2025/hash/136a45cd9b841bf785625709a19c6508-Abstract-Conference.html) |
| *Agentic Plan Caching* (NeurIPS) and *Agent Workflow Memory* (ICML) reuse prior procedures. *LongMemEval* (ICLR) tests knowledge updates, and *MemoryArena* (ICML) evaluates memory used to take action across sessions. | Treat retrieved procedures as suggestions. Test the action the successor takes when a previously successful procedure or result becomes stale. [Plan Caching](https://proceedings.neurips.cc/paper_files/paper/2025/hash/9549f7d06700f0966d5f938f1d11022a-Abstract-Conference.html) · [Workflow Memory](https://proceedings.mlr.press/v267/wang25bx.html) · [LongMemEval](https://arxiv.org/abs/2410.10813) · [MemoryArena](https://proceedings.mlr.press/v306/he26am.html) |
| *Build Systems à la Carte* (ICFP) formalizes dependency-based rebuilding. *Ekstazi* (ICSE) tracks dynamic file dependencies for regression test selection. *in-toto* (USENIX Security) checks supply-chain steps against signed provenance. | Reuse depends on the inputs a check relied on. Verify provenance and applicability separately. Compare against a dependency-aware rerun policy. [Build Systems](https://www.microsoft.com/en-us/research/publication/build-systems-la-carte/) · [Ekstazi](https://users.ece.utexas.edu/~gligoric/papers/GligoricETAL15Ekstazi.pdf) · [in-toto](https://www.usenix.org/conference/usenixsecurity19/presentation/torres-arias) |
| *Conformal Risk Control* (ICLR) shows how to calibrate a monotone loss under stated assumptions. | Reserve statistical calibration for choices such as how much context to send. Missing or unbound verification inputs require deterministic abstention. [Paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html) |

## Implemented and measured

The first improvement makes evidence from a traced Python command with an
audited socket operation ineligible for reuse. The receiving agent gets
`unbound-network-activity` and a rerun action. Trace events contain no
network arguments or payloads. Older records remain readable, with a fresh
verification required before reuse. Native network operations outside the
socket audit hooks remain an evidence coverage gap.

In one synthetic comparison, a local TCP service changed the byte returned
to an otherwise unchanged check. `4463f8d` returned `reuse` for the earlier
pass, although the command now failed. With the guard, the same transition
returned `unknown` and the fresh command failed. The tradeoff is that a
stable local service can also trigger a rerun. The result establishes the
behavior of this fixture. [Tracer scope](authenticated-handoff-evidence.md#54-soundness-assumptions-and-known-false-stops)

## How to test defensibility and demand

1. **Prove the cross-provider workflow.** Use actual Claude Code → Codex
   and Codex → Claude Code sessions. Pair cases at the same interruption,
   workspace state and budget. Compare with repository only, structured
   notes, and the same Entroly handoff with all checks rerun. Include a
   dependency-aware policy such as pytest-testmon on supported workloads.
2. **Publish the decisions and the denominators.** Use a fresh verification
   or a known dependency mutation as ground truth. Report stale results
   accepted, valid checks skipped, task completion, total cost per solved
   task and time to a verified result. Freeze the policy before testing
   held-out repositories. Report sample sizes and intervals by provider pair
   and dependency class. Under independent trials, even zero misses in 30
   cases gives a one-sided 95% upper bound of roughly 9.5%. Repeated fixtures
   from the same repository can share failure modes.
3. **Publish the conformance fixtures and support existing transports.**
   Start with one client adapter and a versioned evidence reference the
   recipient can resolve and verify. A2A carries tasks and artifacts, ACP
   manages editor-agent sessions, and MCP exposes tools and resources.
   Agent Relay already supports switching execution, making it a useful
   comparison for handoff usability. [A2A](https://a2a-protocol.org/v1.0.0/specification/) · [ACP](https://agentclientprotocol.com/protocol/v1/session-setup) · [MCP](https://modelcontextprotocol.io/specification/2025-11-25/architecture) · [Agent Relay](https://www.agent-relay.dev/cli/run)
4. **Sell the verified outcome to platform teams.** Start with teams that
   already switch coding agents and can measure repeat verification or
   recovery work. Seek paid pilots for managed host identity, evidence
   policy and audit retention. Measure repeated handoffs across distinct
   providers, cost per successful handoff and renewals. Those are stronger
   evidence of commercial pull than stars or connector count.
