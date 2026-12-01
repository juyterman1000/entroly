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
name in 2/20 cases. Selected source spans included it in 20/20, and the full
source pools included it in 20/20. Probe construction deliberately required
the exception to be absent from the query and target file's index.

The current run is linked to its source revision and harness hash. Its
substring test can credit a name appearing elsewhere in the delivered pool.
The artifact records output sizes for each probe. It measures whether text
contains the required evidence. It provides historical evidence for choosing
an implementation read when a question needs a function body.
[Artifact](../benchmarks/results/tool_read_evidence.json) · [Harness](../benchmarks/regime_boundary.py)

The public SDK recovery artifact records 13 exact source-span recoveries on
two pinned files with Entroly 1.0.69. Recovery depends on the referenced
backing store and source bytes remaining available.
[Artifact and environment](../benchmarks/results/receipt_public_integrity.json)

## Measure a workflow change on your own tasks

### Check activation before a comparison

Run these commands from the project you intend to measure.

```bash
entroly doctor --json
entroly activation status --json
entroly usage --json
```

`activation status` reports hook receipts for the current project. Read
`state`, `latest`, `latest_age_seconds`, `active_freshness_seconds`, and
`inactive_reason` together.

| State | Interpretation |
| --- | --- |
| `active` | The latest qualifying native hook receipt is within its freshness window and the recorded lifecycle checks pass |
| `stale` | The latest qualifying receipt is older than that window |
| `observed_degraded` | Receipts exist, but the latest considered run did not qualify |
| `inactive` | A later uninstall or runtime check invalidates the recent receipt |
| `unobserved` | The project has no recorded hook events |

The current window is seven days. For a new experiment, inspect a receipt
from the actual run and its host. A `no_match` receipt can qualify as active
when native selection ran successfully and found no matching context.
[Status implementation](../entroly/agent_activation.py) ·
[Activation lifecycle tests](../tests/test_activation_status_inactive.py)

`usage` reads the configured provider usage ledger. If the command reports
that the ledger is missing, configure `ENTROLY_USAGE_LEDGER` on the proxy
process that will record traffic. Read the same ledger when collecting
results.
[Usage guide](gateway-accounting.md)

### Include cache categories and recovery

This worked example uses assumed input rates of $10 per million uncached
tokens and $1 per million cached-read tokens. It covers input charges only.

| Input category | Baseline | Changed request |
| --- | ---: | ---: |
| Cached-read tokens | 1,000 | 200 |
| Uncached tokens | 0 | 200 |
| Total input tokens | 1,000 | 400 |
| Calculated input charge | $0.001 | $0.0022 |

Input falls by 60%, while the calculated input charge rises by 120%.
The calculation illustrates a possible cache tradeoff. The rates are
assumptions, and the example represents no measured provider bill.

Reproduce the arithmetic with Entroly's ledger pricing function.

```python
from entroly.usage_ledger import TokenUsage, UsagePricing, price_usage

rates = UsagePricing.from_values(
    input_per_million=10,
    cache_read_per_million=1,
    output_per_million=0,
)
baseline = TokenUsage(cache_read_tokens=1000)
changed = TokenUsage(cache_read_tokens=200, uncached_input_tokens=200)
print(price_usage(baseline, rates)[0])  # 1000 microdollars
print(price_usage(changed, rates)[0])   # 2200 microdollars
```

For an actual comparison, include cache-write charges, output, retries,
verification calls, and follow-up recovery reads. Report priced-request
coverage and any requests without a known price. A receipt's byte fidelity
and a task's successful completion are separate measurements.
[Traffic receipt accounting](traffic-receipts.md) ·
[Usage ledger implementation](../entroly/usage_ledger.py)

For the reported GPT-6.2 Responses instruction-cache regression, the proxy
offers a model-scoped, opt-in request-shaping workaround. Check the
applicability rules and compare usage counters on your own repeated requests.
[Responses instruction caching](responses-instructions-cache.md)

### Collect paired task results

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
