# Live gateway accounting and cache-aware routing

Entroly can use provider-reported token usage to maintain an idempotent local
cost ledger and to avoid model switches that would discard a valuable warm
prompt cache.

Both persistent accounting and catalog-backed routing are operator-controlled.
Entroly never downloads or invents provider prices.

**Release availability:** complete CSV exports above 10,000 rows and Gemini
thinking-token accounting were added after the published 1.0.93 artifacts.
Until these corrections appear in a package release, use a source checkout
containing them. The behavior below describes that source implementation.

## Configuration

Set a durable SQLite path to enable the ledger:

```bash
export ENTROLY_USAGE_LEDGER=.entroly/usage.sqlite3
```

A trusted ingress can attach bounded cost-allocation dimensions:

```bash
export ENTROLY_TRUST_USAGE_HEADERS=1
# The ingress sets x-entroly-team, x-entroly-project, and x-entroly-tool.
```

Leave this disabled for direct or untrusted clients. When enabled, the reverse
proxy must remove client-supplied `x-entroly-*` attribution headers and inject
authenticated values. Invalid or oversized dimension values are ignored.

Set a versioned pricing catalog to calculate cost and enable the cache-economics
gate for RAVS recommendations:

```bash
export ENTROLY_PRICING_CATALOG=/etc/entroly/pricing.json
export ENTROLY_RAVS_ROUTER=1
```

Example catalog structure:

```json
{
  "source": "internal-finops-catalog-2026-06-28",
  "models": {
    "openai:model-name": {
      "input_per_million": "0.00",
      "output_per_million": "0.00",
      "cache_read_per_million": "0.00",
      "cache_write_per_million": "0.00"
    },
    "anthropic:*": {
      "input_per_million": "0.00",
      "output_per_million": "0.00",
      "cache_read_per_million": "0.00"
    }
  }
}
```

The values above are schema examples, not current provider prices. Replace them
with the rates from the organization’s approved billing catalog. Exact
`provider:model` entries take precedence over a `provider:*` fallback. An
invalid catalog prevents proxy startup; a configured catalog that lacks either
model in a proposed RAVS switch keeps the current model.

Normal SSE forwarding retains only the final bounded transcript tail for usage
parsing. The default is 256 KiB and can be adjusted from 16 KiB through 1 MiB:

```bash
export ENTROLY_USAGE_SSE_TAIL_BYTES=262144
```

## Accounting model

The ledger normalizes these components:

- uncached input tokens
- cache-read input tokens
- cache-write input tokens
- output tokens

For Gemini `generateContent`, output includes both `candidatesTokenCount` and
the separately reported `thoughtsTokenCount` (or their SDK snake-case names).
Thinking can be billable even when no visible answer is returned. See Google's
[usage fields](https://aistudio.google.com/api-reference/generate-content)
and [thinking pricing](https://aistudio.google.com/docs/thinking#pricing).
These components are merged independently across cumulative SSE frames, so
separate updates and repeated terminal frames neither lose nor duplicate usage.
Entroly does not infer thinking by subtracting other counters from
`totalTokenCount`, which can include additional categories.

Earlier ledger rows are not rewritten or backfilled: records made before
thinking was included may understate output and catalog-derived cost. Corrected
accounting can therefore show a higher cost for the same reported usage. This
does not change provider charges, prices, model settings or request contents.

Cost is stored as integer micro-USD:

```text
cost =
  uncached_input * input_rate
  + cache_read * cache_read_rate
  + cache_write * cache_write_rate
  + output * output_rate
```

Rates are USD per one million tokens, so multiplying tokens by a rate produces
micro-USD directly. Decimal arithmetic and half-up rounding avoid binary
floating-point drift.

If usage is present but no price is available, Entroly stores the token event
with zero computed cost and an `unpriced:provider:model` provenance marker.
This preserves usage for later reconciliation without presenting a fabricated
invoice amount.

Request IDs are unique ledger keys. An identical replay is idempotent; a replay
with different provider, model, token, cost, or pricing identity raises a
conflict. Verification recovery calls use deterministic `:recovery:N` attempt
suffixes because each successful provider call is independently billable.

## Reconcile recorded usage

```bash
entroly usage --db .entroly/usage.sqlite3 --since 7d --json
entroly usage --db .entroly/usage.sqlite3 --since 7d --csv > usage.csv
```

CSV exports include every matching record, including ledgers above 10,000
requests. `--limit` controls the interactive event listing, not CSV exports.
An export reads one SQLite snapshot, so requests recorded while it runs appear
in a later export. The CSV keeps the existing columns and orders records by
newest timestamp, then request ID for ties.

Compare exported row counts, token totals and micro-USD totals with the JSON
summary using the same filters and a fixed time window. For a live ledger,
separate commands may observe different snapshots; use a closed window or a
consistent SQLite backup when reconciling. Rows marked `unpriced:` have usage
but no catalog-derived cost; their zero cost must not be treated as free usage.
Neither the CSV nor the JSON summary proves savings or successful task quality.

## Cache-aware routing

RAVS remains the quality and risk gate. Cache economics run only after RAVS has
recommended a different model.

The cache router projects cost over a bounded turn horizon and compares:

- the current model with provider-observed cached prefix tokens
- the recommended model with a cold prefix on the first turn
- provider-specific cache TTL
- cache read and write rates
- expected new input and output tokens
- a switch hysteresis threshold

Cache state is learned only from provider usage fields. Entroly does not infer a
hit from conversation shape. A lease is reusable only for the same conversation
anchor, provider, model, stable prefix hash, and unexpired TTL.

## Operations

The guarded `/stats` endpoint exposes:

- `provider_cache.active_leases`
- `provider_cache.observed_hits`
- `provider_cache.observed_misses`
- `provider_cache.routing_stays`
- `provider_cache.routing_switches`
- `provider_cache.last_decision`
- `usage_accounting.recorded`
- `usage_accounting.unpriced`
- `usage_accounting.failures`
- `usage_accounting.ledger`

Back up, retain, and delete the SQLite ledger under the same policy as other
billing telemetry. The ledger stores identifiers and normalized usage metadata,
not prompt or response content.
