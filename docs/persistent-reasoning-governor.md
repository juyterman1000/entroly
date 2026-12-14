# Persistent reasoning governor (SDK preview)

The governor is an advisory, stateless policy for hosts that already execute
long-running model tasks. It detects uncached input and reasoning-token spikes
against a robust prior median and identifies a repeated, externally verified
lack of progress. It is not a replacement for native persistent reasoning or
the host's goal lifecycle.

## Zero collection boundary

The SDK module accepts only bounded integer token counters and tri-state
boolean observations in a caller-owned tuple (at most 32 steps). It accepts
no prompts, tool arguments or outputs, chain-of-thought, code, paths, model
names, identifiers, timestamps, or content fingerprints. It stores no history,
creates no files or receipts, starts no worker, has no network client, writes
no logs, makes no provider calls, and has no telemetry or federation integration.
The output is a fixed action and fixed signal categories, without counts.
Only the caller retains the window, if it elects to do so.

This is a **feature-scoped** zero-collection/zero-retention contract, not a
claim about all Entroly features, the host, the operating system, or the model
provider. The host must not persist or export the supplied counters/decisions
if an end-to-end zero-retention deployment is required. Python process memory
is not a secure-erasure mechanism. Existing Entroly proxy, recovery, logging,
accounting, and optional telemetry are separate surfaces; see [Privacy](../PRIVACY.md).
Do not enable those surfaces for this standalone evaluation.

## Host interface

```python
from entroly.reasoning_governor import (
    ReasoningObservation, ReasoningUsage, assess_persistent_reasoning,
)

# Values are synthetic. Use provider-reported final per-step usage in production.
step = ReasoningObservation(
    ReasoningUsage.from_openai_counts(
        input_tokens=12000, cached_tokens=11000,
        output_tokens=3000, reasoning_tokens=2500,
    ),
    progress=True,       # host has independently verified a milestone
    repeated=False,      # host did not observe a repeated unsuccessful outcome
)
decision = assess_persistent_reasoning((step,))
assert decision.action.value == "observe"  # insufficient baseline, not waste
```

The host must normalize cumulative streaming updates into distinct completed
steps, keep one window per task and comparable model/phase, and never mix
tenants or send raw provider envelopes. Use None for any unreported usage or
unverified signal. For other providers, construct ReasoningUsage only from
documented counts; reasoning is a subset of output and cached input is excluded
from uncached input. Do not manufacture missing values. The host may supply a
budget_exhausted boolean from its own budget policy; Entroly does not infer
remaining quota. A repeated flag means the host observed a repeated unsuccessful
result or cycle, not merely the same tool or legitimate polling.

## Policy

- Compare the latest count with the median of at least three known prior counts,
  with an absolute floor (4096 by default) and relative multiplier (3 by default).
- Spikes alone yield observe; expensive productive reasoning is not waste.
- Review requires either the explicit budget-exhausted signal or a suffix of
  three (configurable) repeated outcomes with independently verified no progress.
- Missing evidence yields observe; it never means zero spend or a failed task.
- Continue means no observed advisory threshold was met, not proven efficiency.
- No action cancels, retries, reroutes, edits, or sends a provider request.
  A host can choose whether to display an advisory or request operator review.

The preview is transport-independent and deliberately not wired into proxy,
Codex or OpenClaw hooks yet. A provider-internal persistent run that exposes no
intermediate usage or progress cannot be monitored live by this interface.
Provider continuation IDs, reasoning items (including encrypted items), clock
and steering events, tool-call IDs, and all native protocol semantics remain
untouched because the governor never receives requests or responses.

## Validation and next integration gate

Run `pytest tests/test_reasoning_governor.py -q`. Synthetic tests cover missing
usage, subset accounting, cache spikes, productive reasoning, confirmed loops,
bounded windows, no I/O/logging, dependency isolation, and cross-call statelessness.
They do not establish provider-side token savings or full-process network
isolation. Before enabling any host integration, require protocol pass-through,
multi-tenant isolation, deny-network/filesystem canaries and paired
task-quality/cost benchmarks with unmodified native persistent reasoning.
