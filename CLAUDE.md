# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Gstack Operating Protocol

Use a gstack-style workflow for non-trivial Entroly work: **Think -> Plan -> Build -> Review -> Test -> Ship -> Reflect**.

Entroly is an auditable context-control plane for AI agents, not a normal utility library. Every change must preserve trust: receipts must remain explainable, compression must remain reversible, verification must fail closed, and release automation must stay boring.

### Default workflow

1. Clarify the smallest useful user outcome before writing code.
2. Challenge the product claim: what is the real wedge, what can be cut, and what evidence would prove it?
3. Lock architecture before implementation: data flow, state transitions, failure modes, and test matrix.
4. Implement the smallest safe change.
5. Review for production bugs, trust regressions, packaging breakage, and overclaims.
6. Run targeted tests first, then expand to release tests if packaging/native surfaces changed.
7. Ship with a rollback path and exact verification commands.
8. Record any fragile release or test behavior so the next agent does not repeat it.

If gstack skills are installed, prefer this sequence:

```text
/office-hours -> /plan-ceo-review -> /plan-eng-review -> implement -> /review -> /qa or targeted tests -> /ship -> /retro
```

If gstack is not installed, follow the same workflow manually.

### Entroly trust invariants

Do not merge a change that weakens these invariants:

- **Receipt honesty:** selected context, omitted evidence, risks, hashes, and token ratios must be inspectable.
- **Reversibility:** compressed or summarized context must remain traceable back to source spans.
- **Fail-closed verification:** WITNESS, RAVS, and native-status checks must degrade safely, not silently claim confidence.
- **Local-first operation:** no surprise remote calls for ranking, receipts, verification, or diagnostics. **Two** paths acquire the engine over the network. Do not add a third, and do not widen either.
  1. **Package repair, consent-gated.** `entroly/self_heal.py` installs `entroly-core` from the configured package index (normally PyPI) only when the user calls `entroly.repair()` or opts in with `ENTROLY_ENABLE_SELF_HEAL=1` (startup repair in `simulate`, `perf`, `demo`, `proxy`, and `serve`). Nothing is downloaded by default. Repair is a package install — no code, prompts, or telemetry leave the machine — it is skipped when the engine is present, and `ENTROLY_NO_SELF_HEAL=1` or `ENTROLY_AIR_GAP=1` override consent. Never repair from an import path.
  2. **Container image, not consent-gated.** `entroly serve` pulls `ghcr.io/juyterman1000/entroly:<version>` when the native engine is unusable and Docker is available, or when `ENTROLY_DOCKER_IMAGE` asks for the container. This is the designed remedy for a missing engine rather than an oversight: `tests/test_serve_launcher_native_first.py` asserts the fallback runs and mounts the project read-only. It announces the pull on standard error, and `ENTROLY_NO_DOCKER=1` runs the installed engine instead. No other subcommand reaches it — every other token routes to the local CLI, and a bare `entroly` under an MCP host starts the local server directly.

  Without either path, selection never reads the query, so reductions are reported as unearned instead of measured. Every network recipient must appear in `PRIVACY.md`; `scripts/check_egress_disclosure.py` fails the build when the runtime gains a destination the policy does not name. This invariant read as a single consent-gated carve-out while the container pull was already shipping, so the claim a reviewer checked was not the behavior they would observe.
- **Cache stability:** prompt prefixes should remain byte-stable unless intentionally changed.
- **Release consistency:** Python, Rust, WASM, npm, Homebrew, docs, and native minimum versions must agree.
- **Benchmark honesty:** claims must include baseline, token budget, workload, and caveats.

### Review checklist

Before approving a PR, answer:

- Does this change affect context selection, receipts, WITNESS, RAVS, routing, cache alignment, or packaging?
- Are old and new behaviors covered by tests or a reproducible command?
- Could this silently disable Rust/native acceleration or verification?
- Could it break PyPI, npm, Homebrew, Docker, or binary release paths?
- Does the README or docs overclaim compared with measured results?
- Is the failure mode visible to the user?

## Build & Install

```bash
# Install Python package with all extras (includes Rust engine)
pip install -e ".[full]"

# Compile Rust core -> Python bindings (required after Rust changes).
# Must run from entroly-core/: Cargo.toml lives there, not at the repo root,
# and maturin fails with "Can't find Cargo.toml" if invoked from the root.
cd entroly-core && maturin develop --release

# Rust only
cd entroly-core && cargo build --release
```

## Test

```bash
# Full Python test suite
pytest tests/ -v --tb=short --timeout=60

# Single test file
pytest tests/test_cli.py -v --tb=short

# Rust unit tests
cd entroly-core && cargo test --lib

# Functional smoke test
python tests/functional_test.py
```

### Release test matrix

For packaging/release changes, add these checks before publishing:

```bash
python -m build
python -m twine check dist/*
python -m pip install --force-reinstall dist/*.whl
entroly doctor
```

For Homebrew changes, verify the PyPI sdist URL and SHA-256 from the PyPI JSON API before updating the formula.

## Lint

```bash
# Python
ruff check entroly/

# Rust
cd entroly-core && cargo clippy --all-targets -- -D warnings
```

## Run

```bash
entroly              # Start MCP server (STDIO)
entroly proxy        # HTTP reverse proxy on localhost:9377
entroly go           # Full onboarding (detect IDE, generate config)
entroly dashboard    # Interactive dashboard
entroly health       # Codebase health grade (A-F)
```

## Architecture

The system has two layers: a **Python orchestration layer** (`entroly/`) and a **Rust computation engine** (`entroly-core/`), bound together via PyO3/maturin. Python handles MCP protocol, HTTP proxy, CLI, and flow orchestration. Rust handles all compute-heavy work at 50-100x Python speed.

### Entry Points

| Entry | File | Purpose |
|-------|------|---------|
| MCP server | `entroly/server.py` | Thin wrapper — delegates computation to Rust |
| HTTP proxy | `entroly/proxy.py` | Intercepts API calls, injects compressed context |
| CLI | `entroly/cli.py` | 20+ commands via Click |
| Public SDK | `entroly/sdk.py` | `compress()` / `compress_messages()` |

### Epistemic Router (5 Flows)

`epistemic_router.py` selects which pipeline runs for each query:

1. **Fast Answer** — beliefs are fresh, act immediately
2. **Verify Before Answer** — beliefs are stale, recompile + verify first
3. **Compile On Demand** — no beliefs exist, index + extract + verify
4. **Change-Driven** — triggered by PR/commit, analyzes blast radius, updates vault
5. **Self-Improvement** — repeated failures trigger skill synthesis -> promote/prune

`flow_orchestrator.py` executes the selected pipeline. `query_refiner.py` expands vague queries before routing.

### Rust Core Modules (`entroly-core/src/`)

| Module | Role |
|--------|------|
| `knapsack.rs` | Token-budget solver: KKT-dual soft bisection + greedy fill, with a bounded quantized 0/1 DP fallback (exact only at one-token granularity). The large-set modular fallback takes the better of density-greedy and the best feasible singleton, earning the classic ½ bound — **not** (1-1/e) |
| `knapsack_sds.rs` | IOS: submodular diversity selection over a multiple-choice knapsack (4 resolutions per fragment: `Full`, `Skeleton`, `Belief`, `Reference`). The subtractive redundancy penalty can break monotonicity, so no tight worst-case ratio is claimed |
| `entropy.rs` | Shannon entropy = information density per token |
| `semantic_dedup.rs` | SimHash O(1) duplicate detection |
| `bm25.rs` | TF-IDF + BM25 relevance ranking |
| `depgraph.rs` | Cross-file import/dependency resolution |
| `prism.rs` | Reinforcement loop — learns fragment->outcome mappings |
| `cogops.rs` | Unified engine combining all of the above |
| `sast.rs` | Static security scanning (151 rules) |
| `archetype.rs` | Role-based context presets |

### Knowledge Vault (`vault.py`)

Persistent learning store under `vault/`:
- `vault/beliefs/` — durable code-entity understanding (confidence, staleness, sources)
- `vault/verification/` — challenges and staleness tracking
- `vault/actions/` — task outputs, PR briefs
- `vault/evolution/skills/` — skill specs with test cases and fitness metrics

Every artifact carries `claim_id`, `entity`, `status`, `confidence`, `sources`.

### RAVS (`entroly/ravs/`)

Request Aware Verifier System — routes tasks to the cheapest capable model:

- `router.py`: Bayesian confidence tracking; routes to Haiku by default, escalates to Opus if confidence < 80%
- `verifiers.py`: Deterministic executors (run tests, lint, file reads) — zero LLM cost
- `capture.py`: Observes outcomes for the confidence update loop
- `controller.py`: Manages the Bayesian state
- `report.py`: Session/weekly cost savings reports

Fail-closed: unknown or low-confidence -> Opus.

### Context Compression Pipeline

```text
Query -> Query Refiner -> Epistemic Router -> Rust CogOps Engine
         (expand)         (5-flow select)    (knapsack + entropy + BM25 + SimHash + depgraph)
                                                      |
                                              Vault Manager (read/write beliefs)
                                                      |
                                              RAVS (route to cheapest model)
                                                      |
                                              LLM API -> PRISM feedback -> Evolution Daemon
```

### Evolution Daemon (`evolution_daemon.py`)

Monitors failed queries -> clusters by entity -> synthesizes skill SOPs (`skill_engine.py`) -> benchmarks (`benchmark_harness.py`) -> promotes (fitness >= 0.7) or prunes (fitness <= 0.3). Spend-gated: learning cost must be covered by projected savings.

Federation (`federation.py`) shares anonymized learned patterns across all instances via GitHub — no servers, no cloud cost.

## Codebase Graph

Treat the package as a directed import graph before reading files. Rebuild it
whenever you need to orient:

```bash
python scripts/codebase_graph.py              # hubs, cycles, reachability
python scripts/codebase_graph.py --json g.json
python scripts/codebase_graph.py --check      # non-zero if anything is unreachable
```

Measured on the `entroly` 1.0.91 checkout: **422 modules, 1,182 import edges,
209,136 lines.** Re-run the command above rather than trusting this line; it is
a snapshot, and it has now gone stale three times: it sat at 1.0.80 numbers
(311 / 859 / 158,852) while the tree grew by 21 modules underneath it, then at
1.0.83 numbers (332 / 915 / 167,087) while it grew by another 36.

### Entry points are narrower than they look

`[project.scripts]` declares three console entries, and none of them is
`entroly/cli.py`:

| Console command | Module |
|---|---|
| `entroly` | `entroly.docker_launcher_safe:launch` |
| `entroly-memory` | `entroly.memory_cli:main` |
| `entroly-compression-mcp` | `entroly.compression_mcp:main` |
| `entroly-repository-mcp` | `entroly.repository_intelligence.mcp:main` |
| `entroly-work` | `entroly.work_graph_cli:main` |
| `entroly-work-graph-mcp` | `entroly.work_graph_mcp_server:main` |

Plus `python -m entroly` (`entroly.__main__`) and `import entroly` / `entroly.sdk`.
**Reachability must be computed from these**, not from `cli.py`. 373 of 422
modules are reachable; the other 49 (16,199 lines, 7.7% of the tree) are imported
only by tests and benchmarks.

Reachable is weaker than it sounds. `--json` also reports `lazy_only_reachable`:
modules whose every inbound edge is an import *inside a function body*, so they
are pulled in only if that function runs. There are **145** of them (79,709
lines). A module there with no real call site is a zero-caller capability that
`unreachable` cannot see — a 2,148-line addition once passed `--check` on the
strength of one lazy import in an uncalled method. Before promoting anything in that set to a README
claim, give it a real product path — a test that imports a module directly does
not prove a user can reach it. Note the set is *growing* (37 → 44), so it is
accumulating faster than it is being wired up or deleted.

### Architectural hubs (PageRank over imports)

`repository_intelligence.models`, `tokens`, `codec`, `path_safety`,
`context_receipts.models`, `compression_retrieval_store_secure`, `cli_recover`,
`models.registry`, `vault`, and `config` are the current highest-blast-radius
modules by PageRank over static imports. This list also drifts: `esg`, `server`,
`native_status` and `tree_sitter_support` were in the top ten at 1.0.83 and are
not now, so re-rank before using it to judge blast radius.

### Native boundary

24 modules import `entroly_core` (PyO3). Each must explicitly provide a
semantically compatible fallback or fail closed behind the shared native
capability gate; importability alone is not proof of compatibility. `--json`
lists them under `native_boundary`.

### Known import cycles

4 cycles — but the largest is a **113-module** strongly connected component,
26.8% of the package, around `entroly/__init__` ↔ `auto_index` ↔ `cache_aligner`
↔ `compression_proxy_live` and the proxy stack. It contains every shipped entry
point: `entroly`, `entroly.sdk`, `entroly.cli`, `entroly.server`,
`entroly.proxy`, and `entroly.codec`.

The cycle *count* fell from 7 while the largest cycle grew from 31 to 99 to 113 — smaller
cycles were absorbed into the big one rather than broken, so counting cycles
hides the regression. Verify with the forward/backward reachability intersection
from any member, not by the cycle count.

Import order in that cluster is load-bearing — prefer a function-local import
over a new module-level one. A module-level import that closes another edge into
this component is effectively unreviewable: nothing in it can be imported,
tested, or reasoned about in isolation.

## Key Constraints

- Rust changes require `maturin develop --release` before Python tests will pick them up.
- Receipt fragments carry exact UTF-8 byte offsets plus recomputable source and
  fragment SHA-256 digests. Preserve the cross-backend byte-fidelity contract
  and run the receipt fidelity/selection regressions before documenting exact
  recovery.
- RAVS is fail-closed — always routes to Opus when uncertain; never sacrifice correctness for cost.
- Vault beliefs are machine-auditable: every write must include `claim_id`, `entity`, `confidence`, and `sources`.
- Token-negative learning contract: evolution daemon cannot spend more on skill synthesis than the projected savings budget.

## Release Discipline

### Never hand-maintain the list of version surfaces

```bash
python scripts/bump_version.py 1.2.3     # rewrites, then verifies the whole tree
python scripts/check_version_staleness.py --list   # audit at any time
```

`bump_version.py` rewrites ~57 targets across ~38 files and then sweeps the
repository for anything it missed, failing with the offending paths. **Do not
edit version strings by hand and do not trust a list in a document** — a list is
what failed. This section previously named 13 surfaces; the real count is over
40, and the 1.0.82 bump left **seven manifests behind** because they were added
after that list was written:

- `.claude-plugin/plugin.json` — beside the `manifest.json` that *was* listed
- the Codex and Gemini agent bundles, and `gemini-extension.json`
- `skills/entroly-evidence-operations/entroly-bundle.json`

Each declares the product version to a *different host*, so the release would
have told Claude, Codex and Gemini it was the previous version. Nothing failed:
a stale version is valid JSON that parses and loads.

Older strings hid further back. Three functional-test suites previously printed
a banner naming version 0.2.0 — eighty releases behind — because a literal
inside `print()` has nothing checking it; they now read `entroly.__version__`.
`BENCHMARKS.md` had declared an engine version written in the v1.0 founding
commit and never touched again. The same "v0.19.x roadmap" sentence sat in three
packaging READMEs; fixing two by hand missed the third.

### The rule the checker enforces

A version string must equal `entroly/__init__.py` if it **declares or pins the
product as it is now**. It may be older if it **records something that
happened**.

That distinction is load-bearing. A naive sweep finds **631** old version
strings, and almost all are correct: release notes for 1.0.47 say 1.0.47
forever, a benchmark that ran on 1.0.59 must keep saying so, a test fixture is
the input proving the bump rewrites 1.0.39 to 1.0.40, and `Cargo.lock` records
`serde 1.0.4` because that is serde's version. Rewriting those destroys
provenance or breaks the build.

So archives are recognised by path (`docs/releases/`, `docs/investigations/`,
`benchmarks/results/`, `tests/`, lock files, `*_EVIDENCE*`) and past-tense
phrasing is recognised in prose. **If the checker fails, fix the version — do
not add the file to the archive list.** If a live line is genuinely about
history, write it in past tense.

### Two files deliberately lag

`packaging/scoop/entroly.json` and `packaging/homebrew/entroly.rb` pin a
*published* artifact with a verified SHA-256. Moving them before that release
exists points at a 404 with a hash matching nothing. They advance **after** the
release is cut and the checksum re-verified.

### Tagging

Release is tag-driven. Merge to `main` first, then tag the **post-merge commit
on main** and push the tag. Tagging a branch commit that is later squash-merged
orphans the tag permanently, and every publish then fails with "Production
source is not contained in canonical main".

After a release, verify the published package first, then update downstream
formulas/checksums.
