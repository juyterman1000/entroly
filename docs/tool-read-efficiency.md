# Reduce repeated reads and measure their effect

Use the smallest read that includes the evidence your next action needs.
A structure view helps locate a function. A body question needs implementation
lines. A diff helps review a change when its earlier version is available.

## Choose a read mode

The installed MCP server exposes `smart_read`. These arguments operate on a
path inside the project root.

| Situation | Arguments |
| --- | --- |
| Locate declarations and signatures | `file_path="src/service.py", resolution="structure"` |
| Inspect a known implementation range | `file_path="src/service.py", line_start=40, line_end=80` |
| Read the complete source | `file_path="src/service.py", resolution="full"` |
| Inspect changes against captured source | `file_path="src/service.py", resolution="diff", previous_source=earlier_source` |
| Expand an identical read again | Add `fresh=true` |
| Isolate deliveries for workers sharing one MCP connection | Give each worker its own `read_scope` |

Pinned full reads and exact line ranges preserve the requested source text.
A pinned view can exceed the requested budget and reports `over_budget`.
The structure view uses the native skeleton engine where supported and
reports `structure_backend="full-fallback"` when it delivers full source.
[Read implementation](../entroly/server.py) · [Resolution implementation](../entroly/semantic_resolution.py)

Within a session and read scope, byte-identical rendered output can return
an opaque `~NNN` handle after its first delivery. The receiving context
needs that earlier delivery to interpret the handle. Independent sessions
and caller scopes have separate delivery histories.
[Delivery regression coverage](../tests/test_resolution_override.py)

## Evidence and limits

The recorded function-body experiment has 20 probes at a nominal
6,000-token budget. Its signature-only index included the required exception
name in 0/20 cases. Selected source spans included it in 20/20, and the full
source pools included it in 20/20. Probe construction deliberately required
the exception to be absent from the query and index.

The artifact records output sizes for each probe. It measures whether text
contains the required evidence. It provides historical evidence for choosing
an implementation read when a question needs a function body.
[Artifact](../benchmarks/results/regime_boundary.json) · [Harness](../benchmarks/regime_boundary.py)

The public SDK recovery artifact records 13 exact source-span recoveries on
two pinned files with Entroly 1.0.69. Recovery depends on the referenced
backing store and source bytes remaining available.
[Artifact and environment](../benchmarks/results/receipt_public_integrity.json)

## Measure a workflow change on your own tasks

Freeze the task set, source revision, model, tool permissions, and completion
tests before comparing your existing read workflow with one using explicit
read modes. Alternate execution order and use fresh sessions for independent
runs. Count failures and retries.

Record these values for every task in both runs.

- Completion and test outcomes, including whether the required source
  evidence was delivered.
- Model turns and tool calls, alongside logical operations such as files
  inspected or checks run. Document how each operation is counted.
- UTF-8 bytes of the actual tool responses, including expanded repeat reads.
- Provider-observed input, cached-input and output tokens, and the provider's
  applicable pricing or invoice data.
- Time to the first useful source read and time to verified completion,
  including indexing, startup and follow-up recovery.

Report results per task and across the full set. Retain raw measurements
locally so another person can inspect the calculation. Reduced tool bytes
and token estimates establish those quantities. Billing and task-completion
measurements establish their corresponding effects.

Entroly's paired evaluation gate can screen a completed JSONL comparison.
Inspect its required fields and thresholds before collecting data.
[Paired gate](../benchmarks/competitive_gate.py)
