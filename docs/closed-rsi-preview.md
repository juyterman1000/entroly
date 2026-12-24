# Closed RSI research preview

Entroly can test a different way to rank files without changing the answer an agent sees. This opt-in experiment learns a ranking and compares **learning rates** for future rankings. It cannot edit source, weights of a language model, its verifier, or the production retrieval policy.

**Default off.** The preview runs in memory in a local MCP server. It makes no additional model calls. Use a separate stdio process for each trusted project and client.

## Try it

Run the repository version containing this feature. Add the flag to your existing local stdio server environment and restart it. For example, from a checkout with Entroly installed in the active environment, a PowerShell smoke test starts with

```powershell
$env:ENTROLY_CLOSED_RSI = "experimental"
python -m entroly.server
```

For an MCP host that manages the process, merge this environment entry into its existing command configuration.

```json
{
  "env": {
    "ENTROLY_CLOSED_RSI": "experimental"
  }
}
```

Only the exact value `experimental` enables it. Both public and full local profiles expose `closed_rsi_status`. The built-in SSE launch, shared engine, and scoped attachment paths do not enable the preview. If you embed the factory in a custom transport, leave the flag unset. Remove the variable and restart to turn it off. Restarting discards the preview's entire state.

## What supplies a label?

The host can attach a request ID to a file read it was already going to make. No extra generation, hidden test execution, or autonomous tool invocation is needed. An unmodified client that never supplies the matching scope will collect no training examples.

1. Call `optimize_context` with a query. Keep the returned `request_id`. At least two distinct relative `file:` sources must be present.
2. When reading a file for that request, pass the same ID in `read_scope` on `read_source_file` (public) or `smart_read` (full). Keep the scope unique to this request. Existing cache isolation still applies.
3. After running the real tests, call `record_test_result` with the same ID and the actual boolean outcome. Only a successfully recorded pass can supply a label. This is a caller report. Entroly does not authenticate the test runner here.
4. Inspect `closed_rsi_status` with `{}`. Compare `shadow_hits` and `fixed_hits` on the same `examples`. A hit means the predicted file was the first scoped read. It does not mean the file was edited or a bug was fixed.

For example, these are arguments for an existing read and a subsequent test report. Substitute a real selected file and request ID. Use `true` only after a passing run.

```json
{"file_path":"src/parser.py","read_scope":"<request_id>"}
```

```json
{"request_id":"<request_id>","passed":true}
```

A cache reference, failed read or empty delivery supplies no label. The first nonempty scoped delivery locks the choice. An out-of-slate first read, a missing read, a failed test or a missing recording consumes the request without training. Repeated outcomes cannot add credit. The normal self-report tool never trains this preview. Concurrent results are processed in settlement order. A policy change invalidates outstanding observations.

## Limits and privacy

The learner looks at at most 64 returned fragments, retaining the first ten distinct relative file candidates. Four voters prefer the original order, path terms, declaration terms, and excerpt terms. It inspects at most 8,192 characters per excerpt and ignores queries longer than 8,192 characters. The voter never opens a file.

The preview stores vote indices, numeric weights, counters and short-lived tags keyed by a fresh random process-local key. It keeps at most 32 pending requests with 15-minute expiry checked on access, 128 recent normalized query tags for deduplication, one 32-example cycle and 64 protected numeric observations. Candidate tags are dropped after the first read. No raw source, paths, queries, request IDs, suite names or test details are saved by the learner or returned by its status tool. Restarting clears it. Keyed tags and aggregate counters still constitute session state.

Existing MCP tools retain their ordinary side effects. For example, optimization can create task dreams and diagnostics, file reads use the ordinary session cache, and test reporting can write the RAVS log and verified task memory. Enabling this preview does not make the rest of Entroly stateless. Use it only where those tools are already appropriate. A caller can influence the observed labels. No downstream authority relies on them.

## How the update rule earns a shadow trial

The initial weights are (0.94, 0.02, 0.02, 0.02). The only rates are 1/16, 1/4 and 3/4. Each update interpolates toward a vector with a 0.02 floor per voter and splits the remaining 0.92 across the voters that predicted the label. If none did, the weights stay unchanged.

- The first eight eligible observations nominate one alternative rate by scoring each prediction before updating. No second candidate can be tried on that cycle's exams.
- Two later windows each start from identical inherited weights. Each fits on four support examples and scores eight separate exam examples. Exam labels never enter the fit.
- A second implementation recomputes the fitted weights in closed form. It checks both windows against original order, frozen weights and the current updater. The proposed descendant must also preserve protected hits. Both windows require improvement, with at least six combined wins over the current updater and at least six combined extra hits over the strongest window controls. Any lost control hit vetoes promotion.
- The accepted ranking and its learning rate affect only future shadow scores. A subsequent miss where the parent or original ordering wins rolls the shadow policy back, clears the partial cycle, and quarantines the rate. The original policy is the fallback beyond one parent.

These deterministic gates demonstrate mechanics. Repeated votes can be correlated. They do not provide inferential guarantees, a coding benchmark, or evidence for a production rollout.

## Reproduce locally

From the repository root with the project and test dependencies installed, run

```sh
python -m benchmarks.closed_rsi_preview
python -m pytest -q tests/test_closed_rsi.py tests/test_closed_rsi_mcp.py
```

The first command replays a fixed synthetic three-file workload through the actual preview. Each arm receives identical candidate text, order and read labels. It includes no model, external data, timing assumptions or token-saving estimates.

| Scripted phase | Eligible reads | Original hits | Shadow hits | Result |
|---|---:|---:|---:|---|
| Separate negative control | 32 | 32 | 32 | Reject change |
| Agreeing file signals | 32 | 0 | 0 | Choose 3/4 after the cycle |
| Misleading last support example | 32 | 0 | 2 | Choose 1/4 after the cycle |
| Later matching pattern | 8 | 0 | 8 | Evaluate inherited rule |
| Drift | 1 | 0 | 0 | Parent wins, restore 3/4 |

The synthetic patterns deliberately favor and then contradict particular voters. The second command also exercises actual MCP client/server calls in memory with temporary projects, including default-off and privacy checks.

### Why shadow only?

An earlier, separate six-issue Django pilot tested a context packing strategy. Both arms solved 1/6. The fixed arm used 122,990 total tokens and 86.873 seconds including grading. The candidate used 123,149 tokens and 108.460 seconds. Both used the same per-task source budget capped at 12,000 tokens. We rejected that strategy. Those historical measurements describe a different experiment and are not reproduced by this scripted benchmark. This PR ships neither the rejected packer nor private pilot artifacts.
