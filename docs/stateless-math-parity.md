# Stateless mathematical capability parity (initial increment)

This is an engineering increment, not an end-to-end privacy certification.
The numerical core accepts bounded caller-supplied scalars and local ordinals.
It never reads code, logs, user identifiers or provider payloads; it returns
decisions. Existing content-bearing host adapters are separate and are not
certified content-free by this change.

## Finite decision equivalence

For each possible caller-supplied scenario s and action a, define integer loss
L(s,a). The regret is L(s,a) minus the minimum loss in that scenario. Minimize
the maximum regret across scenarios, breaking ties by action ordinal.
An action has zero maximum regret iff it minimizes every supplied row: every
regret is nonnegative, so their maximum is zero exactly when each is zero.
This gives exact decision equivalence over the supplied finite uncertainty set,
not arbitrary reconstruction of erased information. The caller must establish
scenario coverage and units. Time O(s*a), space O(a).

## Certified additive selection

Required evidence costs are charged first. Infeasibility is returned rather
than dropping it. The optional dynamic program stores maximum value for each
reachable exact weight. Induction on processed candidates proves optimality:
each feasible subset either includes the current candidate once or excludes it;
the two cases are compared against a snapshot of the previous states.
Tie-breaking is deterministic. O(n*B) time, O(B) state, bounded inputs.
This applies to caller-computed log, shell, file, tool and context candidates;
it does not infer evidence from raw content or claim semantic completeness.

## Stateless hygiene and cache eligibility

Jaccard comparisons use exact integer cross multiplication. Missing or
unverified source/current/contradiction evidence is represented as unknown,
not fabricated. Cache reuse requires all five positive host-verification
signals and an explicitly false fresh-request signal. It does not verify
the host's claims or own a cache.

## Legacy wire adapters

Public MCP responses omit only named optional diagnostics; request full
diagnostics on the initial call to retain them. No handle, store or false
recovery promise. Failure, assurance, provenance, unknown fields stay inline.
Shell projection removes only recognized intermediate Git progress, retaining
unknown lines and treating the line target as soft. Exact recovery is retired;
the host must own originals. The existing shell codec no longer memoizes raw
lines and shingles across calls. These are deliberately conservative choices,
not a claim of equivalent throughput or compression ratios.

## Research and evidence boundaries

The finite minimax and dynamic-programming arguments are elementary, not claims
of research novelty. Future work: robust nonadditive selection, streaming host
adapter contracts, provider usage integration, Rust/WASM parity and independent
proof/benchmark review. No historical recovery without surviving information,
no personalization without distinguishing observations. No crypto can replace
missing information or guarantee an uncompromisable system.

Tests use synthetic inputs, exhaustive small reference problems, three-valued
cache truth tables and targeted I/O denial. Full CI, source review, runtime
canaries, downstream quality and real provider token/cost tests remain required.
