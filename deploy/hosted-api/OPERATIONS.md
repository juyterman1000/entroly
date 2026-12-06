# Production operating procedures

## Ownership and launch inputs

Before provisioning, record the hosting project, domain/DNS owner, approved
recurring budget, service owner, primary on-call and backup, and verified
phone-backed Cloud Monitoring destination (for example a PagerDuty service whose
mobile/voice/SMS escalation reaches those people). An email channel alone does
not meet the phone requirement. No owner, phone destination or cloud account is
invented by this template. Do not paste keys/passwords into chat or Git.

## Costs

GKE is billable. Its [free-tier credit](https://cloud.google.com/kubernetes-engine/pricing)
covers an eligible cluster's management fee, not workload compute. The two API
pods alone are roughly $36/month at listed us-central1 rates and 730 hours,
before Argo CD, Rollouts, External Secrets, two collectors, release Jobs, load
balancing, IPs, registry, telemetry and traffic. **The earlier $75–125 stack
estimate must be recalculated for this expanded control plane.** Obtain a project
calculator quote and spending decision before apply. Trial credits are temporary.

Budget thresholds notify; they do not cap spending. Review actual previous-month
spend on the first of each month: budget vs actual/forecast, expiring credits,
cost per 1,000 successful real-user requests, idle CPU/RAM, autoscaling and
blue-green overlap, metrics/log/trace cardinality and retention, registry images,
network egress/IP/LB charges, and any paid paging service. Record recommendations,
owner and due date. Missing billing access or no deployment must be reported;
estimates and synthetic traffic are not actual spend or adoption evidence.

## GKE provisioning and initial deployment

1. Authenticate gcloud and Application Default Credentials; choose the real,
   billing-enabled project. Configure a protected GCS Terraform backend.
2. Copy `deploy/gcp/terraform.tfvars.example` to ignored `terraform.tfvars`.
   Set project, domain, current operator public IPv4 `/32`, email channels,
   phone-backed channels and agreed budget. Keep `launch_enabled = false`.
3. Run Terraform init/plan, review every resource and cost, and apply the saved
   plan only with spending authorization. Terraform bootstraps GKE and Argo CD
   (pinned Helm chart), registry, Secret Manager containers, IAM/Workload Identity,
   public IP and monitoring. Secret **values** are not put in Terraform state.
4. Obtain cluster credentials using the Terraform output. Point the API domain
   to output `api_ip`. Fill `deploy/environments/gke.yaml` and both project fields
   in `deploy/observability/collector-values.yaml`; commit these non-secret values.
   Keep Argo CD's UI private (ClusterIP/port-forward); configure access/RBAC before
   granting other operators access.
5. In a private directory outside Git, run `create-key.cjs` for a dedicated
   synthetic release user. Upload `api-key.secret.txt` as a version of
   `entroly-api-smoke-key`, and its digest JSON as a version of
   `entroly-api-key-hashes`. Generate individual pilot-user keys separately and
   combine their digests into the hashes secret. The two Secret Manager resources
   are created by Terraform, but values are an explicit operator step:

   ```sh
   gcloud secrets versions add entroly-api-smoke-key --data-file=/private/api-key.secret.txt
   gcloud secrets versions add entroly-api-key-hashes --data-file=/private/hashes.secret.json
   ```

   The raw synthetic key is mounted only into release-analysis Jobs. Ordinary
   user keys are never stored by the API. Secure local file permissions/Windows
   ACLs. Deliver each user's key through an approved private channel.
6. Configure GitHub variables `ENTROLY_GCP_PROJECT`, `ENTROLY_GCP_REGION`,
   `ENTROLY_GCP_WIF_PROVIDER`, `ENTROLY_GCP_PUBLISHER` from Terraform outputs.
   CI can publish images through OIDC, and has no Kubernetes deploy permission.
7. Bootstrap the declarative Applications once:

   ```sh
   kubectl apply -f deploy/argocd/platform.yaml
   kubectl apply -f deploy/argocd/api.yaml
   ```

   All start in manual sync. Sync Rollouts, then External Secrets, then collector.
   Confirm their controllers/CRDs are healthy before syncing the API. Argo CD
   renders Helm and manages the resources; do not also `helm install` the API.
8. Run the hosted API image workflow on main. It validates before publishing.
   Run the image promotion workflow with its immutable digest, inspect the build,
   attestation and checks, and merge the values-file PR. Repository Actions must
   allow PR creation, or use a narrow `ENTROLY_GITOPS_PR_TOKEN`. Default-token PRs
   do not trigger other workflows; promotion validates its render in its own run.
9. Validate the production Helm render without `--template`. Sync the API manually
   and complete the checks below. Only then enable `automated.enabled` **in Git**
   and enable Terraform `launch_enabled` alerts. Routine releases are GitOps PRs.

## Launch verification

- Confirm two ready API replicas in different zones, healthy ExternalSecrets,
  successful Secret Manager access, no Argo CD drift, and healthy Rollouts.
- Confirm certificate Active, DNS, HTTPS-only client use, public `/metrics`
  inaccessible, and successful authenticated smoke from outside the cluster.
- Inspect actual OTLP traces, structured logs and metric series in the GCP
  backend, plus Managed Prometheus SLO counters and dashboards. Check that
  no context/keys appear and that telemetry instances do not collide.
- Verify **phone delivery and acknowledgment** using a temporary test policy;
  restore thresholds afterward. Record date, destination, acknowledgment delay,
  backup escalation and the operator who verified it. Do not merely test email.
- In staging, release a deliberately bad revision to prove preview rejection,
  post-switch public-check failure, automatic traffic return to stable, and
  the Git revert procedure. Preserve AnalysisRun results and failed Job logs.
- Test node/pod loss, overload/429/503/504 handling, a real rollout and rollback,
  timeouts, DNS/TLS failure visibility, and representative authorized load.
  An API outage may prevent counters from being scraped; external checks are
  independent. Local tests and YAML schema checks do not establish these behaviors.
- Onboard identified pilot users with consent to send context to this hosted
  service. Record their first successful requests and start the SLO observation
  period. Claim real-user adoption and achieved availability only with evidence.

## On-call and incidents

Primary on-call acknowledges a page within five minutes; if unacknowledged,
the phone escalation goes to the named backup. Record the actual rota and
escalation in the paging tool before launch. For a solo pilot, name an available
backup or explicitly document the coverage gap; a configured alert is not 24/7 staffing.

Check public reachability and TLS, Argo CD drift, Rollouts/AnalysisRun state,
replicas/zones, quota/CPU/memory/deadlines and the current/previous digest.
For a failed release, let Rollouts abort and return traffic to stable, then revert
the failed digest through a PR. Do not keep resyncing/promoting a failed digest.
Confirm recovery from the public endpoint and close the page only after recovery.
When no healthy stable version exists, mitigate through the last known good
digest, capacity, secret or network repair as appropriate. Preserve evidence.

For **every real incident**, write a blameless postmortem using
[POSTMORTEM-TEMPLATE.md](POSTMORTEM-TEMPLATE.md), including user impact even if
small, a UTC timeline, detection/phone acknowledgment, cause/contributing factors,
rollback/repair evidence, SLO/error-budget impact, and actions with owners/dates.
Publish internally within two business days. Do not invent incidents for practice;
label staging drills as drills. Freeze nonessential releases on exhausted error
budget until recovery and review.

## Rotation and retention

Secret Manager versions refresh through ESO every five minutes. Keep old/new
key digests overlapping while clients migrate. Bump `secrets.revision` in the
environment values and merge to roll pods, because environment variables do not
refresh inside existing containers. Confirm pre/post release gates with the
dedicated synthetic key, then remove compromised/retired digests in a second
rotation. Review secret access, Argo permissions, TLS expiry, image retention and
telemetry retention with the monthly cost review. Budget alerts never authorize
automatic resource deletion or spending changes.
