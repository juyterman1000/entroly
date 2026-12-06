# Entroly hosted optimization API

This is a new, stateless HTTP service for LLM applications. It runs the published
`entroly-wasm@1.0.93` QCCR selector in an isolated worker for each request. It does
not expose the local MCP server, scan a repository, invoke an LLM provider, or
persist context. Existing local integrations continue operating independently.

**Status: deployment candidate, not a running production service.** A manifest,
passing local tests, or a cloud-provider SLA does not establish application uptime
or real-user adoption. Production Flux reconciliation and alert policies start
disabled. Do not enable them until the launch checks below pass.

## API contract

`POST /v1/optimize`, with `Authorization: Bearer <client-key>` and JSON:

```json
{
  "query": "where is session authentication checked?",
  "token_budget": 2048,
  "fragments": [
    {"source": "auth.js", "content": "function authenticate(session) { ... }"}
  ]
}
```

The response contains selected context, original-source SHA-256 commitments,
engine version, and token-estimation/recovery caveats. No server recovery handles
are issued. Clients must retain originals; selection can omit useful evidence.
This endpoint does not claim answer correctness or provider-billed savings.
Token budgets use engine estimates, not a target provider's exact tokenizer.

Limits: 256 KiB body, 100 uniquely named fragments, 4,096-character query,
64–32,768 estimated-token budget, two simultaneous optimization workers per pod,
five-second worker deadline. Excess worker demand returns 503 with Retry-After.
Admission is per pod; there is no global per-client quota or billing system.
For an initial pilot, issue individual keys to a small set of identified users;
use a global quota gateway before offering unrestricted self-service signup.

User context and bearer keys are absent from application logs and metric labels.
Source labels are inert strings and are never opened as filesystem paths.
The pod has no egress permission. Raw bearer keys are not stored by the service;
only SHA-256 digests are configured. The ingress exposes `/v1/optimize` and
`/readyz`, never `/metrics`. GCP infrastructure logs still require access controls
and retention review; no promise about erasing client or cloud-provider copies is made.

## Reliability contract

- Availability target: **99.9% over a rolling 30-day window**.
- SLI: successful 200 responses / authenticated, valid optimization requests
  processed by the application. 500, overload 503 and deadline 504 count as bad.
  Invalid bodies, failed authentication, health checks and metric scrapes are
  excluded. With no requests, availability is undefined, not 100%.
- This is a request-based SLO. Its budget is 0.1% of eligible requests, rather
  than a guarantee of 43.2 minutes of downtime. Edge/DNS/TLS failures that never
  reach the app are outside this SLI and have an independent external check.
- Page on 14.4x error-budget burn over **both 1h and 5m**, or 6x over **both 6h
  and 30m**, following the [Google SRE Workbook](https://sre.google/workbook/alerting-on-slos/).
- Also alert on 10 minutes of missing request-counter telemetry, and public TLS/
  readiness failure for two minutes in multiple check locations. The latter
  covers low-traffic periods, but does not replace an authenticated API smoke check.
- Cloud Monitoring defines the SLO, dashboard, PromQL burn policies and external
  uptime check. GKE Managed Prometheus scrapes the PodMonitoring every 30 seconds.
- Two minimum replicas must span at least two zones; up to four replicas on CPU
  demand. Zero-unavailable rolling updates, startup/readiness/liveness probes,
  a disruption budget, preStop propagation delay and graceful shutdown are set.
  A PDB covers voluntary evictions; it does not guarantee survival of every failure.

Start the observation period only after the first pilot users are onboarded.
Preserve dated traffic, availability, incident and deployment evidence before
making an achieved-uptime or real-user claim. Synthetic checks are not real users.

## Costs and prerequisites

**GKE is not permanently free.** The [GKE free-tier credit](https://cloud.google.com/kubernetes-engine/pricing)
covers an eligible cluster's management fee; workload compute is billed separately.
For us-central1 and 730 hours/month, the two API pods' requested 1 total vCPU,
1 GiB total RAM and 2 GiB ephemeral storage are roughly **$36/month** at the
listed on-demand rates, before Flux pods, load balancing, public IPs, metrics,
registry storage and traffic. This is component arithmetic, not a complete quote.
Plan **roughly $75–125/month** for a small, quiet installation, then replace that
planning allowance with the project's calculator estimate and actual billing.
Autoscaling, request increases, platform resource adjustments and other projects'
use of the management credit can increase the bill. Domain registration is separate.
See [network pricing](https://cloud.google.com/vpc/network-pricing) and
[observability pricing](https://cloud.google.com/products/observability/pricing).
Any trial credit is temporary and must be checked on the actual billing account.

Do not apply this stack under an assumption of zero charges. Budget alerts are
notifications, **not spending caps**. Nothing here provisions resources automatically.

Required: a billing-enabled GCP project, agreed recurring budget, domain/DNS
control, verified on-call notification channel, gcloud + GKE auth plugin,
Terraform, kubectl, Flux CLI, Docker for build verification, and GitHub access.
Run the following operator examples from Linux, macOS or Cloud Shell; adapt
environment-variable syntax if using PowerShell.

## Provision and configure

1. Authenticate with `gcloud auth login` and `gcloud auth application-default login`.
   Create/choose the billing-enabled project. Do not paste credentials into chat.
2. In `deploy/gcp`, copy `terraform.tfvars.example` to ignored `terraform.tfvars`.
   Set the real project, domain, operator public IP `/32`, notification channel,
   and the agreed budget/billing account. Keep `launch_enabled = false` initially.
3. Configure a protected GCS Terraform backend before applying production state.
   Run `terraform init`, `terraform plan -out=production.tfplan`, review all
   resources/costs, then `terraform apply production.tfplan` only with spending
   authorization. The template creates GKE Autopilot, VPC/subnet, image registry,
   static public IP, least-privilege node/publisher identities, GitHub OIDC,
   monitoring and optional billing-budget notifications. No service-account key is used.
4. Run the Terraform output `cluster_credentials_command`. Point the domain's A
   record at output `api_ip`. Set both `REPLACE_DOMAIN` fields in the ingress.
   Update `newName` to output `image_repository`; promotion supplies the digest.
5. Set GitHub repository variables from outputs: `ENTROLY_GCP_PROJECT`,
   `ENTROLY_GCP_REGION`, `ENTROLY_GCP_WIF_PROVIDER`, `ENTROLY_GCP_PUBLISHER`.
   The OIDC trust is restricted to this repository's main branch.
6. Create the namespace with `kubectl apply -f deploy/kubernetes/base/namespace.yaml`.
   In a private directory outside the checkout, run
   `node /path/to/entroly/deploy/hosted-api/create-key.cjs`. Secure the resulting
   files (Windows operators should restrict ACLs). Provision only the digest file:

   ```sh
   kubectl -n entroly-production create secret generic entroly-api-keys \
     --from-file=hashes.json=/private/path/hashes.secret.json
   ```

   Deliver the bearer key to the intended pilot user through an approved private
   channel. Do not commit either file or put the raw key in a command line.
7. Bootstrap Flux with a read-only runtime deploy key:

   ```sh
   flux bootstrap github --owner=juyterman1000 --repository=entroly \
     --branch=main --path=deploy/gitops --personal
   ```

   This writes Flux controller manifests into Git and installs the controllers.
   Review the generated changes. The app Kustomization remains suspended until
   the domain, secret and image are ready. Flux needs outbound GitHub access;
   the application egress restriction does not apply to the flux-system namespace.
8. Merge service changes and run `Hosted API validation and image build`. It tests
   the actual container and publishes an immutable Artifact Registry candidate.
   Use `Hosted API promotion pull request` with the candidate digest. Review the
   source build/attestation and checks; registry existence alone is not approval.
   Configure repository Actions permission to create PRs, or supply a narrowly
   scoped `ENTROLY_GITOPS_PR_TOKEN`. The default GitHub token's PRs do not trigger
   additional workflows; promotion validates the manifest in its own run.
9. Validate the rendered production manifest without `--template`, merge the
   image/domain configuration, change `spec.suspend` to false **in Git**, and merge.
   Flux reconciles the digest; CI has no Kubernetes deployment permission.
   These one-time secret/bootstrap steps are prerequisites to subsequent GitOps
   releases, not an invitation to deploy workload changes with kubectl.

## Launch checks and evidence

Before advertising the endpoint or issuing production keys:

- Verify certificate is Active, DNS resolves correctly, HTTP redirects to HTTPS,
  and `/metrics` is not accessible through the public load balancer.
- Confirm two ready replicas in different zones and no Flux reconciliation errors.
- Run `npm ci --ignore-scripts && npm test` in this directory. With API URL and
  client key in environment variables, run `node smoke.cjs` from a machine outside
  the cluster. This sends only a fixed synthetic authentication fragment.
- Confirm PodMonitoring samples appear in Cloud Monitoring, dashboard queries
  work, the SLO is receiving data, and the public check succeeds from multiple regions.
- Enable alert policies with `launch_enabled = true` and apply the reviewed
  Terraform change. Verify actual notification delivery with a temporary test
  policy/threshold. Revert the test policy after delivery is confirmed.
- In staging, prove CPU overload gives 503/alerts, worker deadlines give 504,
  process crashes recover, one-pod deletion preserves requests, rollout preserves
  requests and reverting the digest restores the previous build. Local tests do
  not establish these cluster properties. Do not deliberately fail production to test alerts.
- Issue per-user keys to an identified pilot cohort, record their consent to send
  context to this hosted service, verify their first successful requests, and
  record measured SLI/error-budget evidence over time.

## Incident and rollback runbook

1. Check external reachability, current errors, request volume, saturation,
   OOM/deadline events and Flux Deployment health. Read context-free logs only.
2. If a recent deployment is implicated, revert its image-digest commit through
   a PR. Merge the revert, then `flux reconcile kustomization entroly-api --with-source`.
   Verify rollout, external smoke, metric recovery and on-call notification closure.
3. If there are no ready replicas, check missing secret, failed pulls, startup
   self-test, zone constraints, quota and resource pressure. Do not solve a
   multi-zone scheduling failure by quietly dropping the availability constraint.
4. For overload, preserve bounded admission. Increase resources/replica ceiling
   through reviewed Git changes only after checking demand and cost. Clients may
   retry 503 with jitter and a small retry cap; do not blindly retry indefinitely.
5. For key compromise, add a new individual key digest, roll pods to load it,
   migrate the affected client, then remove the compromised digest and roll again.
   Config changes to a Kubernetes Secret do not refresh environment variables in
   existing pods; explicitly roll out the Deployment. Keep overlap during rotation.
6. Stop nonessential releases when the rolling error budget is exhausted. Record
   incident times, affected requests, cause, mitigation and follow-up work. Resume
   releases after recovery and review of the budget policy.

## Validation scope

Local Node tests exercise the real pinned WASM engine, key validation, input
limits, isolation, overload metrics and CPU deadline termination. Terraform tests
use a mocked provider, so they validate plan contracts without a GCP login or
creating resources. Kustomize and the manifest checker validate rendered
configuration. CI adds Linux container execution with a read-only filesystem.
None of those substitute for GKE admission, live DNS/TLS, real notification
delivery, workload failure drills, load testing or observed application SLOs.
