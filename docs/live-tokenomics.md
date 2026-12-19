# Live tokenomics and the public-counter contract

Entroly measures value locally without turning a benchmark or package download
into a savings claim. The canonical command is:

```bash
entroly value
entroly value --json
```

The JSON form is an `entroly.value-receipt.v1` document with four evidence
classes:

| Evidence class | Included | Excluded |
|---|---|---|
| `provider_path` | Requests observed by the Entroly proxy, input tokens reduced, and modeled input cost for explicit price-catalog matches | Provider invoices, output-token savings, negotiated prices and requests that bypassed Entroly |
| `local_operations` | Token reduction measured by SDK, MCP, npm and other local operations, plus `modeled_value_at_list_usd`: those tokens priced at the default catalog input rate | Invoice verification; Entroly cannot prove the result reached a paid provider, so this figure is replacement cost and is never added to `provider_path` |
| `legacy_unclassified` | Historical reduction retained for continuity | Public savings totals and current provider-path claims |
| `trust_signals` | Modeled routing value and locally observed verification interventions | Claims that every intervention prevented a real-world failure |

`entroly dashboard` reads the same shared ledger and refreshes the local value
panel automatically. The ledger stores operational counts and aggregate token
measurements, not prompts or source content.

The dashboard also exposes a **Banked Future Value** calculator for
`local_operations.tokens_reduced`. It multiplies locally reduced tokens by a
user-selected USD-per-million-input-tokens rate (default `$1.00/M`). The rate
is stored only in the browser's local storage. This value is a forward-looking
scenario for context that may later replace provider input; it is not added to
provider-bound savings, the realized cost total, or the public community
counter. The machine-readable snapshot labels it
`modeled_future_value_not_realized_savings`.

The proxy also publishes a reconciled all-layer counter and two components:

| Surface | Aggregate | Compression component | Tool-schema component |
|---|---|---|---|
| Prometheus | `entroly_proxy_tokens_saved_total` | `entroly_proxy_compression_tokens_saved_total` | `entroly_proxy_tool_schema_tokens_saved_total` |

The aggregate is the canonical before/after request delta. Components partition
that total and are not added to it again. Tool-schema deferral is measured only
when the caller explicitly supplies `X-Entroly-Active-Tools`; Entroly does not
guess which tools are safe to hide. Forced choices and unnamed provider tools
are retained, and a non-matching allowlist leaves the request unchanged.

## Public-site contract

The website displays checked-in reproducible proof only. It no longer polls a
community collector or receives contributed metrics. It never estimates from
downloads, stars, benchmark ratios or missing observations. Downloads are package
fetches, not users, and are never multiplied by a benchmark ratio to create
savings. The operator's local Context Value Receipt is separate from the public
benchmark.
