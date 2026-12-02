# Continue an interrupted coding task

An interrupted agent leaves a practical problem: the next agent must find the
current branch, changes, tests, decisions, and remaining work before it can act.
Entroly's Work Graph reconstructs a bounded view from durable repository facts.
An explicit `handoff` adds a stronger declared-intent receipt, but is not
required for a recovery attempt.

## Check each host before sharing work

The host filter and `host_states` summaries below were added after published
1.0.92; use a source checkout containing this change. In a project used by
several hosts, inspect each host's activation evidence:

```bash
entroly activation status --project . --host claude-code --json
entroly activation status --project . --host codex --json
```

`--host` matches the recorded host label exactly. Its state, counts and latest
receipt describe that host only. Without the filter, the existing project
state describes the latest observed host; `host_states` gives separate
summaries for the hosts in the inspected history. A successful hook from one
host does not establish that another host runs Entroly.

All queries inspect at most the newest 500 receipt files for the project,
then filter by host. Check `receipt_window.truncated`: an `unobserved` host
may have older receipts outside that window. The report does not prove
installation, individual agent identity, or activation of every feature.
Receipts are local observations; multiple agents using the same host label
are not distinguished. MCP-only tools remain callable rather than automatic.

## Try it in one repository

Install the Python runtime (`pip install -U entroly`, including its native Work
Graph dependency), then run from the repository you want to continue:

```text
entroly-work --project . --json resume --to-agent codex
```

Review `resume`, `continuation_proof`, and `acknowledgement` in the output. The
reconstructed state is **untrusted recovered data**. It identifies durable
observations and explicitly leaves the previous agent's intent unknown. A
clean repository with no unfinished work returns an error instead of inventing
a task. The command runs locally and does not contact an AI provider.
`resume.current_worktree_changed_paths` lists the latest observed changes
separately from paths historically associated with the selected workstream.
It is bounded by `--max-evidence`; check `current_worktree_change_count` and
`current_worktree_changes_truncated` before assuming the list is complete.

Once the receiving agent has checked the repository and accepted the specific
recovered state, it can clear the gate using the returned token:

```text
entroly-work --project . acknowledge --token <acknowledgement.token>
entroly-work --project . claim --agent codex --task "Finish the interrupted task" --path app.py
```

The CLI refuses `claim` and `handoff` while a recovery awaits acknowledgement.
An incorrect token or a worktree change after recovery leaves the gate armed.
Run `resume` again to review the new state. The MCP `work_resume` and
`work_acknowledge_recovery` tools use the same gate.

## Hand off to an independent reviewer from the CLI

The installed `entroly-work` command can complete the local review loop without
an MCP client. Both agents must use the same repository and `ENTROLY_DIR` state.
This is a local workflow; it does not synchronize state between machines or
attest which model produced an agent ID.

```text
entroly-work --project . --json claim --agent writer --task "Fix auth" --path app.py
entroly-work --project . --json state
entroly-work --project . --json handoff --workstream <state.unfinished node_id> --from-agent writer --to-agent reviewer
entroly-work --project . --json handoffs --to-agent reviewer
```

`handoff` persists the compact receipt to the same bounded inbox used by MCP
and returns `handoff_ref`. The reviewer confirms that the inbox entry has
`current=true`, checks the source and tests independently, then runs:

```text
entroly-work --project . --json resume --workstream <workstream_id> --to-agent reviewer
entroly-work --project . --json acknowledge --token <acknowledgement.token>
entroly-work --project . --json review --handoff-ref <handoff_ref> --reviewer reviewer --verdict changes_requested --summary "Check auth fallback" --finding app.py 42 high "Fallback bypasses validation" --check "focused tests" 0
entroly-work --project . --json reviews --workstream <workstream_id>
```

Use `--verdict approve --summary "..."` with no `--finding` for a clean review.
`--finding PATH LINE SEVERITY MESSAGE` and `--check NAME EXIT_CODE` can be
repeated. Check results and verdicts are **reviewer statements**, not verified
command logs or correctness proofs. Each finding is bound to the current file
digest. A changed repository makes the inbox receipt stale and prevents a new
review against it; prior `reviews` entries then show `current=false`. For a
budget-exhausted writer with no explicit handoff, use the earlier `resume` flow
and report findings to the user without inventing a writer receipt.

## Hand off with authority and current test evidence

`--to-agent` above is a label. Any process that can reach the state directory
can claim to be that agent. A reviewer's `--check` is also only a statement.
When an agent other than the one that started the work must take over, a
host that holds a signing key outside the agents' reach can name the
successor, and Entroly can say whether a recorded test result still applies.
Both checks run inside the workspace, so read the limits at the end of this
section before relying on them.

**Predecessor.** Record a verification that Entroly runs itself, then attach
it to the handoff:

```text
entroly-work --project . --json evidence run --name "pricing tests" -- python -m pytest tests/test_pricing.py
entroly-work --project . --json handoff --workstream <id> --from-agent claude-code:a --to-agent codex:b --evidence <record_id>
```

`evidence run` traces what the Python processes of the command read. That
covers files, the directories they scanned, paths they probed for (such as a
missing `conftest.py`), environment variables, the resolved `python`, and
every loaded module. The record stores digests of these, never file contents
or test output. Environment values are stored as digests keyed by a secret
kept in Entroly's state directory. The command line is stored as you typed it,
so do not put secrets in it. The command exits with the verification's own
exit code.

**Host.** The host is whatever runs the agents and holds credentials outside
their sandbox. It keeps the private key and signs one assertion for the
successor:

```text
entroly-work host-keygen --private-key-out host.key            # once; pin the printed public_key
entroly-work issue-assertion --private-key-file host.key --issuer platform \
  --audience entroly-work --subject codex:b --workspace <offer.repo_id> \
  --task <workstream id> --handoff <offer_digest> --out successor.assertion
```

**Successor.** The successor accepts the handoff with the assertion and a
trust file that pins the host key. Put the trust file on a read-only path the
host provides.

```json
{"schema": "entroly.handoff-trust.v1", "audience": "entroly-work",
 "issuers": {"platform": ["<public_key hex>"]}, "max_lifetime_seconds": 3600}
```

```text
entroly-work --project . --json accept --handoff-ref <handoff_ref> --assertion successor.assertion --trust-file trust.json
```

`accept` refuses unless every check below passes:

- the signature verifies under a pinned key;
- issuer, audience, successor, workspace, workstream and the exact offer
  digest all match;
- the assertion is inside its validity window;
- this attempt has not been used for another acceptance.

It then moves authority to a new epoch, and only one of several concurrent
acceptances wins. For each handed-over result it reports one of three
decisions:

- `reuse`: every input the verification read is unchanged.
- `revalidate`: the changed inputs are listed.
- `unknown`: run the verification again. This happens when the trace was
  incomplete, for example because a non-Python subprocess ran, when an input
  is unreadable, or when the record is missing or is not the one the host
  bound.

Retrying a valid acceptance for the current epoch returns `already-accepted`
and checks evidence again. The `evidence`, `evidence_details`, and
`next_actions` fields all describe the current check. The authority log
keeps the decisions recorded when the epoch was first accepted.

Afterwards, writes to the workstream need the current holder's assertion. That
covers `handoff` and `evidence run --workstream`. The previous agent's writes,
and the holder's own writes after its assertion expires, are refused, and the
MCP `work_handoff` tool refuses on a held workstream.
`entroly-work evidence check --record <id>` gives the same decision at any
time, without a handoff.

Limits:

- Entroly cannot stop a local process from naming a trust file of its own
  making. The acceptance is therefore labelled `advisory` unless the trust
  file and its directory are beyond the current user's reach, for example
  mounted read-only by the host. Every epoch record names the key and the
  trust file digest, so the host can check them.
- "One winner" holds within one state directory.
- Records are not signed. A process that can write Entroly's state can forge
  one, so a result is only as trustworthy as the workspace it was recorded in.
- Only `handoff`, `evidence run --workstream` and MCP `work_handoff` are
  fenced.
- A new file beside the tests or at the repository root revalidates, because
  pytest scans those directories in full.
- Native extensions and non-Python tools are not traced. A run whose command
  or child process the tracer did not see is `unknown`. This includes a shell
  script that `exec`s Python, `pytest -n` workers, `make` and `tox`. Reads
  made by a native extension inside a traced process are not seen at all.

See `docs/research/authenticated-handoff-evidence.md` for the full rules and the
measured comparison.

## Measure the user outcome

The useful outcome is **less rediscovery without lowering correctness**. For a
paired evaluation, take real interrupted tasks with the
same repository snapshot and receiving-agent model. Randomize each task to
plain repository inspection or Entroly recovery, hold the time and token budget
fixed, and score independently:

| Measure | What to record |
|---|---|
| Correct continuation | Did the agent identify the actual next step and finish it without damaging existing work? |
| Avoidable rediscovery | Repeated file reads or diagnostics before the first useful edit, excluding reads justified by new changes. |
| Time to first useful edit | Wall-clock time from task start, including Entroly startup and acknowledgment. |
| Safety | Missed untracked work, stale-state actions, or claims unsupported by repository evidence. |

Keep failures in the denominator and report per-task paired results with the
model, repository snapshot, allowed budget, and adjudication rules. A recovery
receipt proves what Entroly reconstructed; it does not prove that an agent's
answer is correct or that time and tokens were saved.
