# Git watcher timeout case

**Question** · How does the Python incremental watcher prevent Git file discovery from hanging?

Entroly selected an excerpt from `entroly/auto_index.py`, the file with the answer. The excerpt contained none of the five code details that explain the timeout behavior. Opening the pinned source directly revealed all five. This case shows why finding the right filename is an incomplete measure of context quality. [Recorded replay](../../benchmarks/results/watcher-context-case.json)

## The incident and the source

The original investigation traced an MCP timeout to a watcher stuck during Git discovery. It documented how the affected process held the index mutation lock and why the fix avoids relying on pipe EOF. The repository’s regression tests cover the bounded discovery path. [Incident write-up](../investigations/P1-optimize-context-timeout.md) · [Regression tests](../../tests/test_git_discovery_cannot_hang.py)

The relevant function is `_run_git`. It captures output in a temporary file, directs the child’s stdout to that file, waits with a wall-clock timeout, catches the timeout, and terminates the process tree. The timeout path returns `None` so discovery can fall back to a filesystem walk. [Pinned implementation](https://github.com/juyterman1000/entroly/blob/42324c50c3520e0e239220383014b41c54b805b9/entroly/auto_index.py#L266-L316)

## What the replay observed

The replay used Entroly source at `4463f8d`, an index of `42324c5`, and a 2,000-estimated-token budget. Its Rust source differs from `4463f8d` only in test formatting.

The JSON also records `native_build_commit`, which is a local working commit that was never pushed. Unlike `implementation_commit` and `corpus_commit`, it cannot be fetched — the remote rejects it as `not our ref` — so that one field is a note about the original machine rather than something a reader can check out. Reproducing from the pinned revisions above builds the engine from `4463f8d` instead, which is the comparison the case rests on. The replay checked for literal code details with whitespace normalized. For the watcher question, all five details were present in the index.

| Evidence expected from `_run_git` | In the selected excerpt | In the pinned source |
| --- | --- | --- |
| Temporary-file capture | No | Yes |
| Stdout directed to the capture file | No | Yes |
| Bounded `proc.wait()` | No | Yes |
| `TimeoutExpired` handler | No | Yes |
| Process-tree termination | No | Yes |

These are observations from one offline retrieval case. The direct source read starts with the file path and line range known. The replay measured excerpt retention and did not generate answers or time a diagnosis workflow.

## Reproduce from a clean index

From a clone of Entroly, check out each of the two pinned revisions as its own
worktree, so the selector revision and the indexed corpus both stay fixed. The
install step builds the native engine from source and requires a supported Rust
toolchain and Python environment.

Both revisions are worktrees on purpose. Your own checkout is never switched, so
this runs with uncommitted changes present and leaves your branch where it was.

```bash
clone="$PWD"
implementation=4463f8dfb929631fcdaaf263bbf820f59f545805
corpus=42324c50c3520e0e239220383014b41c54b805b9
git worktree add --detach ../watcher-impl "$implementation"
git worktree add --detach ../watcher-corpus "$corpus"
cd ../watcher-impl
python -m venv .venv
.venv/bin/python scripts/ci_install_exact_head.py
mkdir -p case-state
ENTROLY_DIR="$PWD/case-state/state" \
  ENTROLY_NO_SELF_HEAL=1 \
  ENTROLY_SOURCE="$(git -C ../watcher-corpus rev-parse --show-toplevel)" \
  .venv/bin/python -m benchmarks.evidence_retention \
  --reindex --budget 2000 --json "$PWD/case-state/evidence.json"
```

The same steps in PowerShell. Only the virtualenv layout and the way
environment variables are set differ.

```powershell
$clone = $PWD.Path
$implementation = "4463f8dfb929631fcdaaf263bbf820f59f545805"
$corpus         = "42324c50c3520e0e239220383014b41c54b805b9"
git worktree add --detach ../watcher-impl $implementation
git worktree add --detach ../watcher-corpus $corpus
Set-Location ../watcher-impl
python -m venv .venv
.venv\Scripts\python.exe scripts\ci_install_exact_head.py
New-Item -ItemType Directory -Force case-state | Out-Null
$env:ENTROLY_DIR = Join-Path $PWD "case-state\state"
$env:ENTROLY_NO_SELF_HEAL = "1"
$env:ENTROLY_SOURCE = (git -C ../watcher-corpus rev-parse --show-toplevel)
.venv\Scripts\python.exe -m benchmarks.evidence_retention --reindex --budget 2000 --json (Join-Path $PWD "case-state\evidence.json")
```

In the JSON report, open the watcher row under `scoped_excerpt_retention.rows`. The recorded result has `source_retained: true`, an empty `missing_from_index`, and five entries under `missing_evidence`. Compare it with the original implementation using Git.

```bash
git show "$corpus:entroly/auto_index.py" | sed -n '266,316p'
```

```powershell
git show "${corpus}:entroly/auto_index.py" | Select-Object -Index (265..315)
```

When you are done, release both worktrees. Run this from your own clone, not
from inside a worktree: Windows refuses to delete the directory you are sitting
in, and the removal half-completes, deregistering the worktree while leaving its
files behind. `--force` is required because the install wrote a virtualenv into
`watcher-impl`.

```bash
cd "$clone"
git worktree remove --force ../watcher-impl
git worktree remove --force ../watcher-corpus
```

```powershell
Set-Location $clone
git worktree remove --force ../watcher-impl
git worktree remove --force ../watcher-corpus
```

The [independent review form](../../.github/ISSUE_TEMPLATE/independent-review.yml) accepts reproducible cases with a pinned revision, query, expected evidence, and observed result.
