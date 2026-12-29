# Entroly on Cloudflare Workers Free

An authenticated HTTPS API selects query-relevant context using the published
`entroly-wasm` QCCR engine pinned in `package.json` (previously validated on `entroly-wasm@1.0.94`;
revalidate `scripts/prepare-wasm.mjs` after publishing a newer `entroly-wasm`).
Keep Entroly's full local workflow for indexing,
checkpoints and recovery; this endpoint provides bounded, stateless selection.

No cluster, Helm, Argo CD, database, paid AI inference or custom domain is needed.
The former community-savings collector source and deployment workflow have been removed.

## Run and verify

Node 24 or newer:

```sh
npm ci
npm run check
npm test
# Bootstrap only. Use a new private directory outside the project.
private_dir="$(mktemp -d)"
node scripts/create-key.mjs "$private_dir/client.env" "$private_dir/production.secret.json"
npx wrangler secret bulk "$private_dir/production.secret.json"
npm run deploy
# Set ENTROLY_API_URL and ENTROLY_API_KEY in your shell without committing them.
node scripts/smoke.mjs
```

Store credentials outside this checkout. The server receives SHA-256 digests,
not plaintext client keys. For rotation, temporarily configure both old and new
digests, switch clients, then remove the old digest. To expire the old key
automatically replace its string in the array with an object containing
`sha256` (the original digest) and `expires_at` (Unix seconds, UTC). Confirm
the replacement works before the cutoff. A malformed or duplicate entry or
a ring without an active digest fails closed. The bootstrap file contains
only one digest and would replace all other clients if used for rotation. Never put a bearer key in a URL.

`POST /v1/optimize` requires `Authorization: Bearer <key>` and JSON:

```json
{"query":"Where is authentication checked?","token_budget":256,"fragments":[{"source":"auth.ts","content":"The bearer token is checked before accepting a request."}]}
```

Limits: 16 KiB body, 16 distinct sources, query up to 1,024 characters, estimated
token budget 64–4,096. Responses include selected excerpts, full-input content
hashes and deployed revision. QCCR may rearrange/select sentences. Retain originals
locally; hashes are commitments, not recovery copies. Estimated tokens, quality
and savings are not guarantees. Do not upload sensitive source without authorization.

`GET /readyz` checks configuration. The authenticated smoke probe also executes
the engine and validates its answer and source commitment.

## Free plan boundary

Workers Free has 100,000 requests/day across the account, 10 ms CPU/request,
128 MB/isolate and a 3 MB compressed script limit. This deployment does not
upgrade the plan. Over-limit traffic may fail; free capacity does not guarantee
99.5% availability. Confirm current limits in the Cloudflare dashboard.
An ingress limit of 120/minute per connecting IP precedes authentication when the edge supplies the address. Shared networks share this limit. Authenticated limits are 30/minute per key and 300/minute for the service **per Cloudflare
location**, approximate rather than a global quota. Unauthorized traffic still
consumes the account request allowance. Use only synthetic fixtures for probes.

## Releases and operations

The Cloudflare API workflow validates PRs. After merge, main deploys from Git,
runs an authenticated smoke check and restores the previous single-version
deployment on smoke failure. The smoke check verifies the Worker revision
from Wrangler's structured deployment output and the pinned engine. During
rollout and rollback, it allows up to 12 observations within 90 seconds for
healthy responses to converge. Authentication, cache and integrity failures
stop the check immediately. Rollback must serve the saved Worker revision.
Configure the `cloudflare-production` GitHub
environment with `CLOUDFLARE_API_TOKEN` (Workers edit scoped as narrowly as possible),
`ENTROLY_API_KEY` (dedicated synthetic-monitor client), and variable
`ENTROLY_API_URL`. Provision server digests separately. Never reuse the local
Wrangler OAuth token as a permanent CI credential.

Cloudflare native deployments supply version history; `npx wrangler rollback
<version-id> --yes` restores code, not secret values. Record and check secrets
separately. A deployed source-map bundle enables debugging; application logs contain
only event types, counts, status and engine version. Watch authentication failures and throttling separately from service failures. Invocation logs are disabled to avoid
logging inbound authorization headers. No request contents are logged or stored.

Availability target: 99.5% successful authenticated, valid, within-limit requests
over 30 days. Count service-caused 5xx, timeouts and quota-exhaustion failures;
exclude malformed/unauthorized traffic and intentional per-client throttling.
Latency target: 95% of eligible requests below 1 second at the caller.
Use Cloudflare request/error/CPU metrics and external authenticated synthetic
probes; a readiness-only check does not prove selection works.

The separate Cloudflare API SLO monitor workflow requests a real selection check on a five-minute
schedule, carries 30 days of synthetic samples in rolling
two-day artifacts, and opens an issue assigned to the repository owner on 14.4×
availability burn in both 1 hour and 5 minutes, or 6× in both 6 hours and 30 minutes.
After a successful main push deployment, the monitor also runs a pair of
authenticated checks 60 seconds apart. A failed first check stops the pair.
The monitor identifies itself as Entroly-SLO and requests JSON.
Each failed probe fails its job and reports a fixed category or status code.
Two consecutive failed observations open an incident even after a scheduling
gap. A gap of at least 15 minutes emits a warning. Two successes less than
15 minutes apart with cleared burn and latency conditions are required to
resolve an incident. An external heartbeat is still needed to detect total
scheduler silence. Sparse
windows have minimum sample thresholds. Synthetic availability is separate from
the real-request SLO. GitHub schedules can be delayed or disabled; they are best
effort, not a guaranteed paging system. Enable and test GitHub mobile issue and
failed-workflow notifications before relying on phone delivery. The workflow
records no request contents or credentials in artifacts.
Use the monitor's manual `notification_test` input to test an owner-assigned
notification from the actual workflow identity without simulating an outage.

Monthly: verify Workers Free remains $0, inspect account-wide request and CPU
usage, authentication failures, rate limiting and error-budget consumption.
Record every real incident with impact, timeline, cause, rollback, measured SLO
impact and follow-up owners. Deployment smoke rollback cannot detect a later
incident; use version history for manual recovery.
