# Entroly hosted optimization API

**Status: draft deployment candidate. No cloud resources or real-user traffic have
been established.** Tests and configuration do not prove achieved uptime. See
[OPERATIONS.md](OPERATIONS.md) for launch, on-call, incident and cost procedures.

The API runs the pinned `entroly-wasm@1.0.93` QCCR selector in a fresh worker for
each request. It does not expose the local MCP host, index local repositories,
invoke LLM providers, retain context, or share state between users.

## Production design

| Surface | Implementation |
| --- | --- |
| Kubernetes | GKE Autopilot infrastructure; Helm profile for an existing single-node k3s pilot |
| Infrastructure | Terraform creates GCP infrastructure and bootstraps pinned Argo CD with Helm |
| Delivery | Argo CD renders the API Helm chart from Git; image-digest promotion uses a PR |
| Safe release | Argo Rollouts blue-green, preview and public post-promotion analysis, automatic abort/traffic rollback |
| Telemetry | Allowlisted OpenTelemetry traces, metrics and logs over OTLP to a private collector; GCP backend and dashboards |
| SLO | 99.5% request availability and 95% successful processing within two seconds, rolling 30 days |
| On-call | Error-budget, latency, missing-telemetry and public TLS/readiness alerts to verified phone-backed channels |
| Secrets | GCP Secret Manager + External Secrets + Workload Identity, no service-account JSON keys |
| Cost | Budget notifications, bounded resources, monthly actual-spend review; no claim of free GKE |

GKE defaults to two API replicas across at least two zones, scaling up to four.
Blue-green releases temporarily require **two ReplicaSets**, so the HPA ceiling
does not cap total rollout pods at four. Existing local agent integrations remain
independent of this new API. Old Flux/Kustomize deployment files have been removed.

## API

`POST /v1/optimize` over HTTPS with `Authorization: Bearer <client-key>` and JSON:

```json
{
  "query": "where is authentication checked?",
  "token_budget": 2048,
  "fragments": [{"source": "auth.js", "content": "function authenticate(session) { ... }"}]
}
```

Responses contain selected context, original-source SHA-256 commitments, engine
and release versions, and explicit estimation/recovery caveats. Clients must
retain originals: no server recovery copies are stored. Selection may omit useful
evidence; no answer-quality or provider-billed cost saving is guaranteed. Token
budgets use engine estimates rather than the target provider's exact tokenizer.

Limits: 256 KiB JSON, 100 uniquely named fragments, 4,096 query characters,
64–32,768 estimated-token budget, two concurrent workers per pod and five-second
worker deadline. Saturation returns 503; worker timeout returns 504. Each key
allows 60 valid requests per minute **per pod**, then 429 with Retry-After.
Invalid authentication/bodies and policy quota rejections are excluded from the
SLI. This limiter is not a global quota or billing system; effective allowance
increases with replicas. Use identified pilot users; add a shared quota gateway
before unrestricted self-service signup.

## SLO scope and release gates

Availability = 200 responses / authenticated, valid, within-quota optimization
requests processed by the app. Overload 503, deadline 504 and internal 500 count
as failures. Latency-good = successful eligible requests processed within two
seconds / all eligible requests. Processing starts after body validation; this is
not client-perceived network latency. No traffic means no measured availability.
Valid synthetic release requests also enter these counters; distinguish them
from real-user adoption evidence.

The error budget is 0.5% of eligible requests, not a contractual downtime allowance.
DNS/TLS/edge failures that never reach the app are separately covered by external
checks. Burn alerts use both 1h/5m at 14.4x and 6h/30m at 6x. Latency alerts require
a sustained breach and at least 20 requests in five minutes. Low-traffic endpoint
coverage comes from the independent multi-region public check.
A separate non-paging alert reports an exhausted rolling availability budget
once there are at least 20 eligible requests.

For subsequent releases, Argo Rollouts tests the preview Service before switching.
It then waits 30 seconds for ingress propagation and sends 30 authenticated
requests through the **public TLS endpoint**, checking the intended image digest,
response content, all-success status, and sample p95 at most two seconds. Missing
samples, wrong revision, errors or slow results fail the analysis. Post-promotion
failure or error switches traffic back to the stable ReplicaSet automatically;
the old revision remains for 600 seconds. Initial deployments still need manual
launch checks because there is no previous stable revision to restore.

An abort preserves availability, but **does not revert Git**. Revert the failed
digest through a PR before the next release. Argo CD ignores HPA-owned replicas
and Rollouts-owned Service hash selectors, avoiding reconciliation fights.
These gates catch a defined synthetic workflow, not every possible regression.
Live controller/ingress rollback behavior must be demonstrated in staging.
See [Argo blue-green analysis](https://argoproj.github.io/argo-rollouts/features/bluegreen/).

## Telemetry and data handling

The app emits request spans (10% sampled), counters/histograms, and structured
completion logs with status, duration, service instance and revision. It does not
auto-instrument headers, accept caller baggage, record exception strings, or emit
keys, query text, fragments, file paths or fingerprints. Export queues and worker
admission are bounded. Exporter failures do not change request results.

The collector accepts OTLP/HTTP only inside the cluster and exports all three
signals to Google Cloud via Workload Identity. Managed Prometheus separately
scrapes stable SLO counters. The Terraform dashboard contains availability,
latency, rate, errors and quota rejections; Cloud Trace and Cloud Logging hold
correlated traces/logs. OTLP is vendor-neutral; Dynatrace or Splunk can be used by
changing the collector exporter and managing its credentials in Secret Manager.
No Dynatrace/Splunk account is assumed or connected here.

The API pod is non-root, read-only, has no Kubernetes token, and can egress only
to DNS and the private collector. Public ingress exposes only the optimization
route and readiness. Cloud infrastructure records still need access/retention
controls; no claim is made about deleting client or provider-side copies.

## Profiles and validation

`deploy/environments/gke.yaml` is the production candidate. The k3s values are a
pilot profile for an **existing** node, with one minimum replica, no zone spread,
no GCP CRDs, and no default telemetry backend. Before using it, configure a TLS
certificate, private OTLP collector/backend, secret management, on-call routing
and compatible NetworkPolicies. One node cannot survive loss of that node;
multiple pods do not remove that failure domain. This profile is not evidence
for a 99.5% uptime claim, and this change does not provision a k3s VM or cluster.

Local/CI checks include real-engine HTTP tests, actual OTLP export and redaction,
release-gate failure scenarios, Terraform mocked-plan contracts, Helm rendering
for both profiles, and CRD validation against the pinned Rollouts chart. CI also
validates the collector configuration and runs the actual non-root/read-only
Linux API container. GCP IAM, live secrets, cloud export, phone delivery, TLS,
rollout rollback, load capacity and real-user SLOs remain launch checks.
