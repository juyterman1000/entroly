# Provider usage metrics

Entroly can send the provider usage it records to an existing OpenTelemetry
meter. This bridge requires 1.0.93 or later. For a source checkout, install
it with `python -m pip install .`.

The bridge is off by default. It requires all three:

- `ENTROLY_PROVIDER_USAGE_OTEL=1` in the proxy configuration;
- `ENTROLY_USAGE_LEDGER=/path/to/usage.sqlite3` for durable, idempotent accounting;
- an OpenTelemetry API and a MeterProvider configured in the proxy process.

Setting an OTLP endpoint alone does not configure a MeterProvider. Entroly does
not install an SDK, create an exporter, choose a collector, or start an export
worker. Use your existing OpenTelemetry bootstrap, or the local console example
below. `ENTROLY_AIR_GAP=1` and `ENTROLY_DISABLE_TELEMETRY=1` suppress this bridge.
Disable it with `ENTROLY_PROVIDER_USAGE_OTEL=0` and restart the proxy.

## Inspect locally before choosing a collector

Install the optional SDK into your environment:

```bash
python -m pip install opentelemetry-sdk
```

Save this as `metrics_proxy.py`:

```python
import os

from opentelemetry import metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    ConsoleMetricExporter,
    PeriodicExportingMetricReader,
)

os.environ["ENTROLY_PROVIDER_USAGE_OTEL"] = "1"
os.environ.setdefault("ENTROLY_USAGE_LEDGER", "usage.sqlite3")
reader = PeriodicExportingMetricReader(
    ConsoleMetricExporter(), export_interval_millis=10_000,
)
provider = MeterProvider(metric_readers=[reader])
metrics.set_meter_provider(provider)

from entroly.cli import main

try:
    main()
finally:
    provider.shutdown()
```

Run `python metrics_proxy.py proxy` and route a real client request through the
displayed proxy address. This starts the proxy; it does not send a provider
request for you. After the provider returns usage, counters appear in your
terminal. To export remotely, configure your own SDK exporter and collector
instead of `ConsoleMetricExporter` and review that recipient's data policy.

## Metric contract

The instrumentation scope is `entroly.provider_usage`.

| Metric | Meaning |
| --- | --- |
| `gen_ai.client.inference.usage.input_tokens` | Provider-reported total input, including cache reads and writes |
| `gen_ai.client.inference.usage.output_tokens` | Normalized provider-reported output; Gemini includes response candidates plus separately reported thinking tokens |
| `gen_ai.client.inference.usage.cache_read.input_tokens` | Cache reads, a subset of input |
| `gen_ai.client.inference.usage.cache_write.input_tokens` | Cache writes, a subset of input |
| `entroly.provider.requests` | New durable usage records, separated by `entroly.pricing.status=priced` or `unpriced` |
| `entroly.provider.cost` | USD calculated from provider usage and the operator's pricing catalog; absent for unpriced requests |

The token counters follow the developing [OpenTelemetry GenAI token
conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-token-metrics.md).
Their names may evolve with that standard. Attributes identify the provider
route, requested model, and operation. Gemini maps to `gcp.gemini`; its operation
is `generate_content`. Chat and Responses routes use `chat`; legacy text
completions use `text_completion`. Modality is `unknown` because the normalized
ledger does not retain a reliable modality breakdown. Only positive token
contributions are emitted.

The Gemini thinking-token correction was added after published 1.0.93. The
bridge itself is available in 1.0.93, but that release's output metric omits
separately reported Gemini thinking tokens. See the
[accounting release availability](gateway-accounting.md) before relying on
that category for reconciliation.

No prompts, outputs, source code, paths, credentials, project/team/tool names,
conversation IDs, request IDs, or arbitrary event metadata are exported by
this bridge. Provider and model names are exported; custom model names can be
sensitive, so review them before enabling a remote exporter.

Configure `ENTROLY_PRICING_CATALOG` for cost metrics using the
[usage ledger pricing schema](gateway-accounting.md#configuration).
Cost includes the ledger's input, cache, and output categories. It is a catalog
calculation, not an invoice or a measured saving attributable to Entroly.

## Read the counters correctly

Compute cache-read token share as `cache_read.input_tokens / input_tokens`.
Do not add cache counters to total input again. Keep the instrumentation scope
separate from SDK or gateway instruments that observe the same request.

The proxy attempts emission once after inserting a new usage record. Replays
of the same request ID do not re-emit. SDK failures cannot interrupt accounting
or provider responses; failed exports are not retried or backfilled from the
ledger. OpenTelemetry delivery is best effort, so use `entroly usage --json`
or `entroly usage --csv` to reconcile durable usage rather than treating the
metrics backend as the billing ledger. Missing provider usage produces no
usage event. Latency, traces, evaluations, and task quality need separate
measurements on the same tasks.
